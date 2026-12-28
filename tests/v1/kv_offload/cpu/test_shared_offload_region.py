# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SharedOffloadRegion."""

import contextlib
import ctypes
import errno
import mmap
import os
import sys
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from vllm.utils.system_utils import get_mp_context
from vllm.v1.kv_offload.cpu import gpu_worker
from vllm.v1.kv_offload.cpu import host_register as host_register_module
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    SharedOffloadRegion,
    _wait_for_file_size,
)

PAGE_SIZE = mmap.PAGESIZE


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _set_spawn_method(monkeypatch):
    # On WSL, NVML is not compatible with fork so vLLM auto-overrides the
    # multiprocessing start method to 'spawn' with a warning. Set it explicitly
    # here so the override is a no-op and the warning is suppressed.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _make_region(
    engine_id: str,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
    num_workers: int = 1,
    rank: int = 0,
    barrier=None,
    populate_shard: tuple[int, int] | None = None,
    populate: bool = True,
    mmap_path: str | None = None,
) -> SharedOffloadRegion:
    assert cpu_page_size % PAGE_SIZE == 0
    return SharedOffloadRegion(
        engine_id=engine_id,
        num_chunks=num_chunks,
        rank=rank,
        kv_bytes_per_chunk=num_workers * cpu_page_size,
        cpu_page_size=cpu_page_size,
        barrier=barrier,
        populate_shard=populate_shard,
        populate=populate,
        mmap_path=mmap_path,
    )


def _cleanup_file(path: str) -> None:
    """Best-effort file removal for test teardown."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _backing_name(engine_id):
    if sys.platform == "win32":
        return rf"Local\vllm_offload_{engine_id}"
    return f"/dev/shm/vllm_offload_{engine_id}.mmap"


def _native_api():
    if sys.platform != "win32":
        raise RuntimeError("Windows mapping API required")
    from vllm.v1.kv_offload.cpu.windows_mmap import _api

    return _api()


def _mock_windows_section_creation(monkeypatch, create):
    api = _native_api()
    monkeypatch.setattr(api, "CreateFileMappingW", create)
    monkeypatch.setattr(api, "CreateFileMappingNumaW", create)


def _backing_exists(name):
    if sys.platform != "win32":
        return os.path.exists(name)
    api = _native_api()
    handle = api.OpenFileMappingW(4, False, name)
    if handle:
        assert api.CloseHandle(handle)
        return True
    if ctypes.get_last_error() != 2:
        raise ctypes.WinError(ctypes.get_last_error())
    return False


def _raw_buffer(mapping):
    return memoryview(getattr(mapping, "buffer", mapping))


def _windows_memory_info(address):
    if sys.platform != "win32":
        raise RuntimeError("Windows memory query required")
    from ctypes import wintypes

    class MemoryInfo(ctypes.Structure):
        _fields_ = [
            ("base", ctypes.c_void_p),
            ("allocation_base", ctypes.c_void_p),
            ("allocation_protect", wintypes.DWORD),
            ("size", ctypes.c_size_t),
            ("state", wintypes.DWORD),
            ("protect", wintypes.DWORD),
            ("type", wintypes.DWORD),
        ]

    query = ctypes.WinDLL("kernel32", use_last_error=True).VirtualQuery
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    query.restype = ctypes.c_size_t
    info = MemoryInfo()
    assert query(address, ctypes.byref(info), ctypes.sizeof(info))
    return info


def _page_residency(mmap_obj: mmap.mmap, length: int) -> list[bool]:
    """Return OS page-residency bits for a writable mapping."""
    page_count = (length + PAGE_SIZE - 1) // PAGE_SIZE
    address = ctypes.addressof(ctypes.c_ubyte.from_buffer(_raw_buffer(mmap_obj)))
    if sys.platform == "win32":
        from ctypes import wintypes

        class WorkingSetExInfo(ctypes.Structure):
            _fields_ = [
                ("VirtualAddress", ctypes.c_void_p),
                ("VirtualAttributes", ctypes.c_size_t),
            ]

        query = ctypes.WinDLL("kernel32", use_last_error=True).K32QueryWorkingSetEx
        query.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        query.restype = wintypes.BOOL
        entries = (WorkingSetExInfo * page_count)()
        for i in range(page_count):
            entries[i].VirtualAddress = address + i * PAGE_SIZE
        if not query(ctypes.c_void_p(-1), entries, ctypes.sizeof(entries)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [bool(entries[i].VirtualAttributes & 1) for i in range(page_count)]

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except AttributeError:
        pytest.skip("mincore is unavailable")

    mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    mincore.restype = ctypes.c_int
    vector = (ctypes.c_ubyte * page_count)()
    result = mincore(ctypes.c_void_p(address), length, vector)
    if result != 0:
        raise OSError(ctypes.get_errno())
    return [bool(value & 1) for value in vector]


@contextlib.contextmanager
def _region(engine_id: str, **kwargs):
    """Context manager: create one region, clean up on exit."""
    r = _make_region(engine_id, **kwargs)
    try:
        yield r
    finally:
        r.cleanup()
        _cleanup_file(r.mmap_path)


@contextlib.contextmanager
def _multi_region(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
):
    """Context manager: create one SharedOffloadRegion per rank, clean up on exit."""
    regions = [
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=rank,
            kv_bytes_per_chunk=num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
        )
        for rank in range(num_workers)
    ]
    try:
        yield regions
    finally:
        for r in regions:
            r.cleanup()
        _cleanup_file(regions[0].mmap_path)


def _race_construct(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
) -> tuple[list[SharedOffloadRegion], list[Exception]]:
    """Spawn num_workers threads that all race to construct SharedOffloadRegion."""
    regions: list[SharedOffloadRegion | None] = [None] * num_workers
    errors: list[Exception] = []
    barrier = threading.Barrier(num_workers)

    def worker(rank: int) -> None:
        barrier.wait()  # all threads start at the same instant
        try:
            regions[rank] = SharedOffloadRegion(
                engine_id=engine_id,
                num_chunks=num_chunks,
                rank=rank,
                kv_bytes_per_chunk=num_workers * cpu_page_size,
                cpu_page_size=cpu_page_size,
            )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return [r for r in regions if r is not None], errors


def _mp_race_construct_and_write(
    engine_id: str,
    num_chunks: int,
    rank: int,
    num_workers: int,
    cpu_page_size: int,
    fill_value: int,
    done_queue,
    cleanup_queue,
    barrier=None,
    replicated: bool = False,
) -> None:
    """Race to construct a SharedOffloadRegion, write fill_value, then wait
    for the parent's cleanup signal before tearing down."""
    try:
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=0 if replicated else rank,
            kv_bytes_per_chunk=cpu_page_size
            if replicated
            else num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
            barrier=(lambda: barrier.wait(30)) if barrier is not None else None,
            populate_shard=(rank, num_workers) if replicated else None,
        )
        if replicated:
            t = region.create_next_canonical_view(cpu_page_size)
            t[:, rank] = fill_value
        else:
            t = region.create_next_worker_view(cpu_page_size)
            t[:, :] = fill_value
        if barrier is not None:
            barrier.wait(30)
        done_queue.put(
            {
                "rank": rank,
                "error": None,
                "contents": bytes(region.base_tensor.numpy())
                if barrier is not None
                else None,
            }
        )
        cleanup_queue.get()  # wait for parent's verification to finish
        del t  # release view before cleanup to avoid BufferError
        region.cleanup()
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_barrier_construct_and_hold(
    engine_id: str,
    rank: int,
    num_workers: int,
    barrier,
    fill_value: int,
    done_queue,
    hold_event,
    replicated: bool = False,
) -> None:
    """Construct with a real cross-process barrier, write, then hold the
    mapping (no cleanup) until the parent SIGKILLs this process."""
    try:
        populate_calls = 0
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            nonlocal populate_calls
            populate_calls += 1
            return get_populate_write_fn(mmap_obj)

        region_module._get_populate_write_fn = track_population
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=2,
            rank=0 if replicated else rank,
            kv_bytes_per_chunk=PAGE_SIZE if replicated else num_workers * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=lambda: barrier.wait(30),
            populate_shard=(rank, num_workers) if replicated else None,
        )
        # The constructor's barrier precedes the creator's unlink.
        barrier.wait(30)
        t = region.create_next_worker_view(PAGE_SIZE)
        if not replicated or rank == 0:
            t[:, :] = fill_value
        barrier.wait(30)
        # fd is only cleared by cleanup(), which this holder never calls.
        if sys.platform != "win32":
            assert region.fd is not None
        if replicated:
            shared_contents_match = bool((region.base_tensor == 1).all())
        else:
            rows = region.base_tensor.view(2, num_workers, PAGE_SIZE)
            shared_contents_match = all(
                bool((rows[:, worker] == worker + 1).all())
                for worker in range(num_workers)
            )
            del rows
        done_queue.put(
            {
                "rank": rank,
                "error": None,
                "inode": os.fstat(region.fd).st_ino
                if sys.platform != "win32"
                else None,
                "path_exists": _backing_exists(region.mmap_path),
                "populate_calls": populate_calls,
                "contents_match": shared_contents_match,
            }
        )
        hold_event.wait()  # parent terminates the holder without cleanup()
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_hisparse_allocate_and_hold(
    instance_id: str, tp_rank: int, local_world_size: int, barrier, done_queue
) -> None:
    """Allocate a shared HiSparse host pool as one TP rank, let each node's
    leader write it, then hold the mapping until the parent SIGKILLs us."""
    try:
        from vllm.v1.hisparse import runtime

        populated: list[tuple[int, int]] = []
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            populate = get_populate_write_fn(mmap_obj)

            def tracked(mm, offset, length):
                populated.append((offset, length))
                populate(mm, offset, length)

            return tracked

        region_module._get_populate_write_fn = track_population
        runtime.pin_tensor = lambda tensor: None
        runtime.check_hisparse_host_memory = lambda size: None
        tp_group = MagicMock(rank_in_group=tp_rank, world_size=4)
        tp_group.barrier.side_effect = lambda: barrier.wait(30)
        runtime.get_tp_group = lambda: tp_group
        runtime.get_tensor_model_parallel_rank = lambda: tp_rank
        config = SimpleNamespace(
            instance_id=instance_id,
            parallel_config=SimpleNamespace(
                data_parallel_index=0, local_world_size=local_world_size
            ),
        )
        _, region = runtime.allocate_hisparse_host_pools(
            config, [PAGE_SIZE], 4, PAGE_SIZE
        )
        pool = region.base_tensor
        leader = runtime.get_hisparse_host_leader_rank(config)
        if tp_rank == leader:
            pool.fill_(leader + 1)
        barrier.wait(30)
        done_queue.put(
            {
                "rank": tp_rank,
                "error": None,
                "leader": leader,
                "inode": os.fstat(region.fd).st_ino,
                "path_exists": os.path.exists(region.mmap_path),
                "populated": populated,
                "total_size": region.total_size_bytes,
                "contents_match": bool((pool == leader + 1).all()),
            }
        )
        time.sleep(60)  # hold the mapping until killed
    except Exception as e:
        done_queue.put({"rank": tp_rank, "error": repr(e)})


@pytest.fixture
def iid():
    """Fresh instance ID for each test."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# create_next_worker_view — shape, stride and storage offset
# ---------------------------------------------------------------------------


def test_create_next_worker_view_shape_and_stride(iid):
    """Returned tensor must have shape (num_chunks, tensor_page_size) and
    stride (row_stride, 1) where row_stride = cpu_page_size * num_workers."""
    with _region(iid, num_chunks=4, cpu_page_size=2 * PAGE_SIZE) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.shape == (4, PAGE_SIZE)
        # num_workers=1 → row_stride = cpu_page_size
        assert t.stride() == (2 * PAGE_SIZE, 1)
        del t


def test_create_next_worker_view_storage_offset_rank0(iid):
    """rank=0 worker's first tensor must start at byte 0 of the mmap."""
    with _region(iid, cpu_page_size=PAGE_SIZE, num_workers=2, rank=0) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.data_ptr() == r._base.data_ptr()  # storage_offset == 0
        del t


def test_create_next_worker_view_storage_offset_rank1(iid):
    """rank=1 worker's first tensor must start cpu_page_size bytes into the mmap."""
    with _multi_region(iid, num_workers=2, num_chunks=4) as (r0, r1):
        t1 = r1.create_next_worker_view(PAGE_SIZE)
        assert t1.data_ptr() == r1._base.data_ptr() + PAGE_SIZE
        del t1


def test_create_next_worker_view_row_stride_with_multiple_workers(iid):
    """With num_workers=4, row_stride must be 4 * cpu_page_size."""
    with _region(iid, num_chunks=2, num_workers=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.stride(0) == 4 * PAGE_SIZE
        del t


# ---------------------------------------------------------------------------
# create_next_worker_view — cursor advancement
# ---------------------------------------------------------------------------


def test_create_next_worker_view_cursor_advances(iid):
    """Each create_next_worker_view call must advance _worker_offset by
    tensor_page_size."""
    with _region(iid, cpu_page_size=3 * PAGE_SIZE) as r:
        assert r._worker_offset == 0
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 2 * PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 3 * PAGE_SIZE  # exactly at area end


def test_create_next_worker_view_exact_fill_succeeds(iid):
    """Allocations whose total exactly equals cpu_page_size must all succeed."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # first half
        r.create_next_worker_view(PAGE_SIZE)  # fills to area end — must not raise


# ---------------------------------------------------------------------------
# create_next_worker_view — overflow guard
# ---------------------------------------------------------------------------


def test_create_next_worker_view_single_overflow_raises(iid):
    """A single allocation larger than cpu_page_size must raise AssertionError."""
    with (
        _region(iid) as r,
        pytest.raises(AssertionError, match="exceeds worker area end"),
    ):
        r.create_next_worker_view(PAGE_SIZE + 1)


def test_create_next_worker_view_cumulative_overflow_raises(iid):
    """Successive allocations that cumulatively exceed cpu_page_size must raise."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # ok — half used
        r.create_next_worker_view(PAGE_SIZE)  # ok — full
        with pytest.raises(AssertionError, match="exceeds worker area end"):
            r.create_next_worker_view(1)  # one byte too many


def test_create_next_worker_view_overflow_does_not_mutate_cursor(iid):
    """A failed create_next_worker_view must leave _worker_offset unchanged."""
    with _region(iid) as r:
        offset_before = r._worker_offset
        with pytest.raises(AssertionError):
            r.create_next_worker_view(PAGE_SIZE + 1)
        assert r._worker_offset == offset_before


# ---------------------------------------------------------------------------
# create_next_worker_view — data correctness and layout
# ---------------------------------------------------------------------------


def test_create_next_worker_view_write_visible_in_raw_mmap(iid):
    """Writes into a create_next_worker_view view must appear at the correct
    raw mmap offset"""
    with _region(iid, num_chunks=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        t[2, :] = 42  # write to chunk row 2

        raw = _raw_buffer(r.mmap_obj)
        # num_workers=1 → row_stride = PAGE_SIZE; chunk 2 starts at byte 2*PAGE_SIZE
        chunk = bytes(raw[2 * PAGE_SIZE : 3 * PAGE_SIZE])
        assert all(b == 42 for b in chunk)
        del raw, t


def test_create_next_worker_view_multi_tensor_layout(iid):
    """Two tensors from the same worker land at consecutive byte offsets per row."""
    with _region(iid, num_chunks=2, cpu_page_size=2 * PAGE_SIZE) as r:
        ta = r.create_next_worker_view(PAGE_SIZE)
        tb = r.create_next_worker_view(PAGE_SIZE)

        ta[:, :] = 1
        tb[:, :] = 2

        raw = _raw_buffer(r.mmap_obj)
        for chunk in range(2):
            row_offset = chunk * 2 * PAGE_SIZE  # num_workers=1
            assert all(b == 1 for b in raw[row_offset : row_offset + PAGE_SIZE])
            assert all(
                b == 2 for b in raw[row_offset + PAGE_SIZE : row_offset + 2 * PAGE_SIZE]
            )
        del raw, ta, tb


def test_create_next_worker_view_multiprocess_slots(iid):
    """Each worker process calls create_next_worker_view and writes distinct data;
    the parent verifies each slot lands at the correct interleaved offset."""
    num_workers = 2
    num_chunks = 4

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()

    # Parent is rank 0 (creator); child is rank 1 (joiner).
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=num_workers * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
    )
    try:
        child = ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                1,
                num_workers,
                PAGE_SIZE,
                22,
                done_queue,
                cleanup_queue,
            ),
        )
        child.start()

        t0 = region.create_next_worker_view(PAGE_SIZE)
        t0[:, :] = 11

        result = done_queue.get(timeout=30)
        assert result["error"] is None, result["error"]

        assert region.mmap_obj is not None
        raw = _raw_buffer(region.mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: rank0 slot wrong"
            assert all(b == 22 for b in w1), f"chunk {chunk}: rank1 slot wrong"

        del raw, t0  # release before finally triggers cleanup
        cleanup_queue.put(True)
        child.join(timeout=10)
        assert child.exitcode == 0
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)


def test_create_next_worker_view_worker_isolation(iid):
    """Writes by worker 0 must not affect worker 1's slot and vice versa."""
    num_workers = 2
    num_chunks = 4
    with _multi_region(iid, num_workers=num_workers, num_chunks=num_chunks) as regions:
        t0 = regions[0].create_next_worker_view(PAGE_SIZE)
        t1 = regions[1].create_next_worker_view(PAGE_SIZE)

        t0[:, :] = 11
        t1[:, :] = 22

        raw = _raw_buffer(regions[0].mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: worker0 slot corrupted"
            assert all(b == 22 for b in w1), f"chunk {chunk}: worker1 slot corrupted"
        del raw, t0, t1  # release before finally triggers cleanup


# ---------------------------------------------------------------------------
# Constructor — creator vs joiner semantics
# ---------------------------------------------------------------------------


def test_creator_flag_set_on_first_open(iid):
    """The first worker to open the file must have _creator == True."""
    with _region(iid) as r:
        assert r._creator is True


def test_joiner_flag_not_set(iid):
    """A second worker opening the same file must have _creator == False."""
    with _multi_region(iid, num_workers=2) as (r0, r1):
        assert r0._creator is True
        assert r1._creator is False


def test_file_exists_after_construction(iid):
    """The backing object must remain openable until peers have attached."""
    with _region(iid) as r:
        assert _backing_exists(r.mmap_path)


def test_file_has_correct_size(iid):
    """The full requested range must be mapped from the backing object."""
    with _region(iid, num_chunks=4) as r:
        if sys.platform == "win32":
            address = r.base_tensor.data_ptr()
            assert _windows_memory_info(address).size == 4 * PAGE_SIZE
        else:
            assert os.path.getsize(r.mmap_path) == 4 * PAGE_SIZE


# ---------------------------------------------------------------------------
# mmap_path
# ---------------------------------------------------------------------------


@pytest.fixture
def region_dir():
    """A fresh directory on /dev/shm (or the OS temp dir on Windows)."""
    base = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.TemporaryDirectory(prefix="vllm_offload_", dir=base) as d:
        yield d


def test_mmap_path_places_every_segment_file(iid, region_dir, monkeypatch):
    """With mmap_path, every segment is created under that identity and nothing
    at the per-engine path, and cleanup removes them all."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    path = os.path.join(region_dir, "region.mmap")
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=3,
        mmap_path=path,
    )
    segments = region._segments
    expected_base = region.mmap_path if sys.platform == "win32" else path
    try:
        assert expected_base != _backing_name(iid)
        assert [p for p, _, _ in segments] == [
            expected_base,
            f"{expected_base}.1",
            f"{expected_base}.2",
        ]
        assert all(_backing_exists(p) for p, _, _ in segments)
        assert not _backing_exists(_backing_name(iid))
    finally:
        region.cleanup()
    assert not any(_backing_exists(p) for p, _, _ in segments)


@pytest.mark.parametrize("relative", [False, True])
def test_mmap_path_checks_free_space_where_the_region_lives(
    iid, region_dir, monkeypatch, relative
):
    """The creator checks free space in mmap_path's directory, not /dev/shm;
    a relative path resolves against the working directory."""
    abs_path = os.path.join(region_dir, "region.mmap")
    path = "region.mmap" if relative else abs_path
    with monkeypatch.context() as m:
        m.chdir(region_dir)
        if sys.platform == "win32":
            for rel_name in ("region.mmap", os.path.join("Local", "region.mmap")):
                abs_candidate = os.path.join(region_dir, rel_name)
                candidate = rel_name if relative else abs_candidate
                with _region(iid, mmap_path=candidate) as creator:
                    creator.base_tensor.fill_(23)
                    with _region(iid, mmap_path=abs_candidate) as joiner:
                        assert joiner._creator is False
                        assert joiner.mmap_path == creator.mmap_path
                        assert (joiner.base_tensor == 23).all()
            return
        check = MagicMock()
        m.setattr(region_module, "check_shm_free_space", check)
        with _region(iid, mmap_path=path):
            assert os.path.exists(abs_path)
        check.assert_called_once_with(
            4 * PAGE_SIZE,
            shm_path=region_dir,
            allocation_name=f"CPU KV offload shared region in {region_dir}",
        )


def test_madvise_success_selects_madvise_population(iid, monkeypatch):
    """Use native advice on Linux and page touching on Windows, for own slots."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int, int]] = []
    fallback_calls: list[tuple[int, int]] = []
    fallback = sor._fallback_populate_write

    def _spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln, id(mm)))

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _spy_madvise)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    num_chunks = 3
    num_workers = 2
    with _region(iid, num_chunks=num_chunks, num_workers=num_workers, rank=1):
        if sys.platform == "win32":
            assert madvise_calls == []
            assert fallback_calls == [
                (PAGE_SIZE, PAGE_SIZE),
                (3 * PAGE_SIZE, PAGE_SIZE),
                (5 * PAGE_SIZE, PAGE_SIZE),
            ]
            return
        # 1 probe (PAGESIZE) + N populate calls (one per chunk per worker column).
        expected_populate = num_chunks  # ranked path: one call per chunk
        mmap_id = madvise_calls[0][2]
        assert madvise_calls == [
            (0, mmap.PAGESIZE, mmap_id),
            (mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
        ]
        assert len(madvise_calls) == 1 + expected_populate
        assert fallback_calls == [], (
            "native-path constructor must not invoke the fallback helper"
        )


@pytest.mark.parametrize(
    "shard, expected",
    [((1, 2), [(3 * PAGE_SIZE, 3 * PAGE_SIZE)]), ((3, 4), [])],
)
def test_populate_shard_prefaults_only_its_share(iid, monkeypatch, shard, expected):
    """Workers that map the same bytes each pre-fault one contiguous share
    (page-rounded; a trailing share may be empty) instead of the whole region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int]] = []

    def populate(mm, off, ln):
        assert not _backing_exists(_backing_name(iid))
        madvise_calls.append((off, ln))

    monkeypatch.setattr(
        sor,
        "_fallback_populate_write"
        if sys.platform == "win32"
        else "_madvise_populate_write",
        populate,
    )
    probe = [] if sys.platform == "win32" else [(0, PAGE_SIZE)]

    def check_population():
        if barrier.call_count == 2:
            assert madvise_calls == [*probe, *expected]

    barrier = MagicMock(side_effect=check_population)
    with _region(
        iid, num_chunks=3, num_workers=2, populate_shard=shard, barrier=barrier
    ):
        assert madvise_calls == [*probe, *expected]
        assert barrier.call_count == 2


def test_deferred_prefault_fills_worker_slots(iid):
    with _region(iid, num_chunks=3, num_workers=2, rank=1, populate=False) as r:
        assert not any(_page_residency(r.mmap_obj, r.total_size_bytes))
        for offset, length in r.prefault_ranges():
            r.prefault(offset, length)
        resident = _page_residency(r.mmap_obj, r.total_size_bytes)
        for offset, length in r.iter_worker_slot_ranges():
            first, last = offset // r.page_size, (offset + length - 1) // r.page_size
            assert all(resident[first : last + 1])


def test_deferred_prefault_shard_covers_region_from_its_share(iid):
    """Workers that share every byte pin all of it, so each pre-faults all of
    it, starting at its own share."""
    with _region(iid, num_chunks=3, num_workers=2, populate=False) as r:
        ranges = r.prefault_ranges((1, 2))
        assert ranges == [(3 * PAGE_SIZE, 3 * PAGE_SIZE), (0, 3 * PAGE_SIZE)]
        for offset, length in ranges:
            r.prefault(offset, length)
        assert all(_page_residency(r.mmap_obj, r.total_size_bytes))


def test_madvise_einval_selects_fallback_for_ranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for every ranked chunk."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=1):
        assert fallback_calls == [
            (mmap.PAGESIZE, mmap.PAGESIZE),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE),
        ]


def test_madvise_einval_selects_fallback_for_unranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for the whole unranked region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=None):
        assert fallback_calls == [(0, 6 * mmap.PAGESIZE)]


def test_fallback_populate_write_preserves_bytes_and_faults_pages():
    """Fallback preserves existing bytes and touches every target page."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    size = 3 * mmap.PAGESIZE
    mmap_obj = mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)
    try:
        if sys.platform != "win32":
            if not hasattr(mmap, "MADV_DONTNEED"):
                pytest.skip("MADV_DONTNEED is unavailable")
            mmap_obj.madvise(mmap.MADV_DONTNEED, 0, size)
        if any(_page_residency(mmap_obj, size)):
            pytest.skip("kernel did not discard anonymous mmap pages")

        mmap_obj[0] = 0xAB
        assert _page_residency(mmap_obj, size) == [True, False, False]

        sor._fallback_populate_write(mmap_obj, 0, size)

        assert _page_residency(mmap_obj, size) == [True, True, True]
        assert mmap_obj[0] == 0xAB
    finally:
        mmap_obj.close()


def test_madvise_unexpected_oserror_propagates(iid, monkeypatch):
    """Only EINVAL triggers the fallback.  Other OSErrors (e.g. EIO) must
    propagate out of __init__, not be silently masked by the fallback branch.
    """
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    monkeypatch.setattr(
        sor,
        "_fallback_populate_write"
        if sys.platform == "win32"
        else "_madvise_populate_write",
        lambda mm, off, ln: (_ for _ in ()).throw(
            OSError(errno.EIO, "simulated I/O failure")
        ),
    )
    with pytest.raises(OSError) as exc_info:
        _make_region(iid)
    assert exc_info.value.errno == errno.EIO


def test_madvise_efault_raises_shm_diagnostic():
    """EFAULT from MADV_POPULATE_WRITE (a full tmpfs) becomes an OSError naming
    /dev/shm, chained to the original error; EINVAL passes through."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    efault = OSError(errno.EFAULT, "Bad address")
    with pytest.raises(OSError, match="/dev/shm") as exc_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=efault)), 0, PAGE_SIZE
        )
    assert exc_info.value.errno == errno.EFAULT
    assert exc_info.value.__cause__ is efault

    einval = OSError(errno.EINVAL, "Invalid argument")
    with pytest.raises(OSError) as einval_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=einval)), 0, PAGE_SIZE
        )
    assert einval_info.value is einval


def test_segmented_region_maps_files_back_to_back(iid, monkeypatch):
    """Rows split over three shm files mapped back to back: each worker sees
    the other's writes in every file, and the creator removes every file."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    # The reservation must not need a writable temp directory.
    monkeypatch.setattr(tempfile, "tempdir", "/nonexistent")
    map_segments = SharedOffloadRegion._map_segments

    def check_reservation(region):
        base = ctypes.addressof(ctypes.c_char.from_buffer(region.mmap_obj))
        in_reservation = False
        with open("/proc/self/smaps") as smaps:
            for line in smaps:
                fields = line.split()
                if "-" in fields[0]:
                    start, end = (int(value, 16) for value in fields[0].split("-"))
                    in_reservation = start <= base < end
                elif in_reservation and fields[0] == "VmFlags:":
                    assert "ac" not in fields[1:]
                    break
            else:
                pytest.fail("Reservation mapping was absent from smaps")
        map_segments(region)

    mapped_sizes = []
    if sys.platform == "win32":
        api = _native_api()
        original_map = api.MapViewOfFile3

        def check_windows_reservation(*args):
            info = _windows_memory_info(args[2])
            assert info.state == 0x2000  # MEM_RESERVE, not committed storage
            assert info.size == args[4]
            mapped_sizes.append(info.size)
            return original_map(*args)

        monkeypatch.setattr(api, "MapViewOfFile3", check_windows_reservation)
    else:
        monkeypatch.setattr(SharedOffloadRegion, "_map_segments", check_reservation)
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=5,
            rank=rank,
            kv_bytes_per_chunk=2 * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=3,
        )
        for rank in range(2)
    ]
    segments = regions[0]._segments
    try:
        if sys.platform == "win32":
            assert mapped_sizes == [4 * PAGE_SIZE, 4 * PAGE_SIZE, 2 * PAGE_SIZE] * 2
        assert [length // PAGE_SIZE for _, _, length in segments] == [4, 4, 2]
        for rank, region in enumerate(regions):
            ranges = list(region.iter_worker_slot_ranges())
            first_row = rank * 5 // 2
            assert ranges[0] == ((first_row * 2 + rank) * PAGE_SIZE, PAGE_SIZE)
            assert sorted(ranges) == [
                ((row * 2 + rank) * PAGE_SIZE, PAGE_SIZE) for row in range(5)
            ]
            region.create_next_worker_view(PAGE_SIZE).fill_(rank + 1)
        rows = regions[0].base_tensor.view(5, 2, PAGE_SIZE)
        assert (rows[:, 0] == 1).all() and (rows[:, 1] == 2).all()
        del rows
    finally:
        for region in regions:
            region.cleanup()
    assert not any(_backing_exists(path) for path, _, _ in segments)


@pytest.mark.skipif(not hasattr(mmap, "MADV_DONTDUMP"), reason="requires MADV_DONTDUMP")
@pytest.mark.parametrize("num_segments", [1, 3])
def test_region_is_left_out_of_core_dumps(iid, monkeypatch, num_segments):
    """Every mapping of the region, segment files included, is skipped by
    core dumps."""
    from tests.utils import core_dumped_bytes

    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=5,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=num_segments,
    )
    try:
        assert len(region._segments) == num_segments
        start = region.base_tensor.data_ptr()
        assert core_dumped_bytes(start, start + region.total_size_bytes) == 0
    finally:
        region.cleanup()


@pytest.mark.parametrize("num_segments", [1, 3])
def test_single_chunk_segments_preserve_shared_canonical_views(
    iid, monkeypatch, num_segments
):
    """Backing boundaries must not change flat HiSparse views or peer writes."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    huge_page = 2 << 20
    pool_bytes = 5 * huge_page + PAGE_SIZE
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=pool_bytes,
            cpu_page_size=pool_bytes,
            num_segments=num_segments,
        )
        for _ in range(2)
    ]
    paths = [path for path, _, _ in regions[0]._segments]
    try:
        assert len(paths) == num_segments
        segments = regions[0]._segments
        assert all(offset % huge_page == 0 for _, offset, _ in segments)
        assert sum(length for _, _, length in segments) == pool_bytes
        if num_segments > 1:
            assert [length for _, _, length in segments] == [
                2 * huge_page,
                2 * huge_page,
                huge_page + PAGE_SIZE,
            ]
        a = regions[0].create_next_canonical_view(pool_bytes)
        b = regions[1].create_next_canonical_view(pool_bytes)
        a.fill_(17)
        assert (b == 17).all()
        b[2 * huge_page - 1 : 2 * huge_page + 1] = 29
        assert (a[2 * huge_page - 1 : 2 * huge_page + 1] == 29).all()
        del a, b
    finally:
        for region in regions:
            region.cleanup()
    assert not any(_backing_exists(path) for path in paths)


# ---------------------------------------------------------------------------
# Multi-worker race — concurrent construction
# ---------------------------------------------------------------------------


def test_multi_worker_race_exactly_one_creator(iid):
    """When N threads race to create the same region, exactly one becomes creator."""
    num_workers = 8
    regions, errors = _race_construct(iid, num_workers=num_workers)
    try:
        assert not errors, f"Workers raised: {errors}"
        assert len(regions) == num_workers, "Some workers failed to construct"

        creators = [r for r in regions if r._creator]
        assert len(creators) == 1, f"Expected 1 creator, got {len(creators)}"
        assert sum(1 for r in regions if not r._creator) == num_workers - 1, (
            f"Expected {num_workers - 1} non-creators, got "
            f"{sum(1 for r in regions if not r._creator)}"
        )

        for r in regions:
            assert r.mmap_obj is not None
            assert not r.mmap_obj.closed
            assert r.total_size_bytes == 4 * num_workers * PAGE_SIZE
    finally:
        for r in regions:
            r.cleanup()
        _cleanup_file(regions[0].mmap_path)


def test_multi_worker_race_shared_memory_visible(iid):
    """After a concurrent construction race, MAP_SHARED is intact across all workers."""
    num_workers = 4
    regions, errors = _race_construct(iid, num_workers=num_workers)
    assert not errors
    try:
        writer_mmap = regions[0].mmap_obj
        assert writer_mmap is not None
        writer_mmap[0:1] = b"\xab"
        for r in regions[1:]:
            assert r.mmap_obj is not None
            assert _raw_buffer(r.mmap_obj)[0:1] == b"\xab"
    finally:
        for r in regions:
            r.cleanup()
        _cleanup_file(regions[0].mmap_path)


@pytest.mark.parametrize("replicated", [False, True])
def test_multiprocess_race_construct_and_write(iid, replicated):
    """N processes race to construct the same SharedOffloadRegion, each writes
    fill_value = rank+1 into their slot; parent verifies interleaved layout."""
    num_workers = 4
    num_chunks = 3

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()
    barrier = ctx.Barrier(num_workers)

    procs = [
        ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                rank,
                num_workers,
                PAGE_SIZE,
                rank + 1,
                done_queue,
                cleanup_queue,
                barrier,
                replicated,
            ),
        )
        for rank in range(num_workers)
    ]
    for p in procs:
        p.start()

    try:
        results = {}
        for _ in range(num_workers):
            r = done_queue.get(timeout=30)
            results[r["rank"]] = r

        for rank, r in results.items():
            assert r["error"] is None, f"rank {rank}: {r['error']}"

        raw = results[0]["contents"]
        assert all(r["contents"] == raw for r in results.values())

        for chunk in range(num_chunks):
            if replicated:
                start = chunk * PAGE_SIZE
                assert raw[start : start + num_workers] == bytes(
                    range(1, num_workers + 1)
                )
                assert not any(raw[start + num_workers : start + PAGE_SIZE])
            else:
                for w in range(num_workers):
                    slot_start = (chunk * num_workers + w) * PAGE_SIZE
                    slot = raw[slot_start : slot_start + PAGE_SIZE]
                    assert slot == bytes([w + 1]) * PAGE_SIZE
    finally:
        for _ in range(num_workers):
            cleanup_queue.put(True)
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
        done_queue.close()
        cleanup_queue.close()
    assert all(p.exitcode == 0 for p in procs)


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def test_cleanup_creator_all_effects(iid):
    """cleanup() on the creator closes mmap, closes fd, and removes the file."""
    r = _make_region(iid)
    path = r.mmap_path
    # captured before cleanup(), which clears both attributes on the region
    fd = r.fd
    mmap_obj = r.mmap_obj
    if sys.platform != "win32":
        assert fd is not None
    assert mmap_obj is not None

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after cleanup"
    assert not _backing_exists(path), "creator should release the backing object"
    if sys.platform != "win32":
        with pytest.raises(OSError):
            os.fstat(fd)


def test_cleanup_non_creator_all_effects(iid):
    """cleanup() on a non-creator closes mmap and fd, but leaves the file on disk."""
    r0 = _make_region(iid)  # creator
    r1 = _make_region(iid)  # joiner
    path = r0.mmap_path
    # captured before cleanup(), which clears both attributes on the region
    fd1 = r1.fd
    mmap_obj1 = r1.mmap_obj
    if sys.platform != "win32":
        assert fd1 is not None
    assert mmap_obj1 is not None
    try:
        r1.cleanup()

        assert mmap_obj1.closed, "mmap should be closed after cleanup"
        assert _backing_exists(path), "creator must retain the backing object"
        if sys.platform != "win32":
            with pytest.raises(OSError):
                os.fstat(fd1)
    finally:
        r0.cleanup()
        _cleanup_file(path)


def test_cleanup_idempotent(iid):
    """Calling cleanup() twice must not raise any exception."""
    r = _make_region(iid)
    r.cleanup()
    r.cleanup()  # must be a no-op


def test_shared_storage_survives_creator_until_last_view_closes(iid):
    creator = _make_region(iid)
    joiner = None
    try:
        creator.base_tensor.fill_(37)
        joiner = _make_region(iid)
        creator.cleanup()
        assert (joiner.base_tensor == 37).all().item()
        joiner.base_tensor.fill_(19)
        assert (joiner.base_tensor == 19).all().item()
    finally:
        creator.cleanup()
        if joiner is not None:
            joiner.cleanup()
    with _region(iid) as fresh:
        assert fresh.base_tensor.count_nonzero().item() == 0


def test_rejected_creator_releases_mapping(iid):
    def reject(size):
        raise RuntimeError("rejected CPU allocation")

    with pytest.raises(RuntimeError, match="rejected CPU allocation"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            creator_memory_check=reject,
        )
    with _region(iid) as fresh:
        assert fresh.base_tensor.count_nonzero().item() == 0


def test_cleanup_unregisters_every_pinned_chunk(iid, monkeypatch):
    """cleanup() must release every chunk from a split host registration."""
    r = _make_region(iid)
    unregister = MagicMock()
    monkeypatch.setattr(region_module, "host_unregister", unregister)
    r.pinned_addresses = [0x100000, 0x200000, 0x300000]
    r.is_pinned = True

    r.cleanup()

    assert unregister.call_args_list == [
        call(0x300000),
        call(0x200000),
        call(0x100000),
    ]


@pytest.fixture
def host_register(monkeypatch):
    """Mock the cross-platform host_register/host_unregister helpers with
    registrations capped at seven pages. The same unregister mock backs both
    pin_mmap_region's rollback path and the region's cleanup() on exit from
    `_region`.
    """
    register = MagicMock(return_value=True)
    unregister = MagicMock()
    monkeypatch.setattr(gpu_worker, "MAX_HOST_REGISTER_CHUNK_BYTES", 7 * PAGE_SIZE)
    monkeypatch.setattr(gpu_worker, "MIN_HOST_REGISTER_SAVED_BYTES", PAGE_SIZE)
    monkeypatch.setattr(gpu_worker, "host_register", register)
    monkeypatch.setattr(gpu_worker, "host_unregister", unregister)
    monkeypatch.setattr(region_module, "host_unregister", unregister)
    return register, unregister


@pytest.mark.parametrize("worker_slot_only", [False, True])
def test_pin_mmap_region_registers_row_aligned_chunks(
    iid, host_register, worker_slot_only
):
    """Chunks end on row boundaries: 3-page rows under a 7-page cap register
    as 6 + 6 + 3 pages, where a raw byte cap would give 7 + 7 + 1. A slot
    spanning the whole row registers the same way."""
    register, unregister = host_register
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        gpu_worker.pin_mmap_region(region, worker_slot_only=worker_slot_only)
        base = region.base_tensor.data_ptr()
        assert register.call_args_list == [
            call(base, 6 * PAGE_SIZE),
            call(base + 6 * PAGE_SIZE, 6 * PAGE_SIZE),
            call(base + 12 * PAGE_SIZE, 3 * PAGE_SIZE),
        ]
        assert region.is_pinned

    assert unregister.call_args_list == [
        call(base + 12 * PAGE_SIZE),
        call(base + 6 * PAGE_SIZE),
        call(base),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows view boundaries")
def test_pin_mmap_region_respects_windows_segment_boundaries(
    iid, host_register, monkeypatch
):
    """Windows cudaHostRegister calls must stay inside a single MapViewOfFile3
    view, both for whole-region and single-chunk worker-slot pinning."""
    register, unregister = host_register
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=5,
        rank=0,
        kv_bytes_per_chunk=2 * PAGE_SIZE,
        cpu_page_size=2 * PAGE_SIZE,
        num_segments=3,
    )
    try:
        # 3 segments of lengths [4, 4, 2] pages; cap=6 pages would cross seg 0->1.
        gpu_worker.pin_mmap_region(region, max_chunk_bytes=6 * PAGE_SIZE)
        base = region.base_tensor.data_ptr()
        assert register.call_args_list == [
            call(base, 4 * PAGE_SIZE),
            call(base + 4 * PAGE_SIZE, 4 * PAGE_SIZE),
            call(base + 8 * PAGE_SIZE, 2 * PAGE_SIZE),
        ]
        assert region.is_pinned
    finally:
        region.cleanup()
    assert unregister.call_args_list == [
        call(base + 8 * PAGE_SIZE),
        call(base + 4 * PAGE_SIZE),
        call(base),
    ]

    # Single-chunk multi-segment worker_slot_only clips the slot at segment edges.
    register.reset_mock()
    unregister.reset_mock()
    huge_page = 2 << 20
    pool_bytes = 5 * huge_page
    slot_bytes = 3 * huge_page
    monkeypatch.setattr(gpu_worker, "MIN_HOST_REGISTER_SAVED_BYTES", PAGE_SIZE)
    region2 = SharedOffloadRegion(
        engine_id=f"{iid}-slot",
        num_chunks=1,
        rank=0,
        kv_bytes_per_chunk=pool_bytes,
        cpu_page_size=slot_bytes,
        num_segments=3,
        populate=False,
    )
    try:
        gpu_worker.pin_mmap_region(region2, worker_slot_only=True)
        base2 = region2.base_tensor.data_ptr()
        # Segments are [2*2MiB, 2*2MiB, 1*2MiB]; slot [0, 3*2MiB) splits at 2*2MiB.
        assert register.call_args_list == [
            call(base2, 2 * huge_page),
            call(base2 + 2 * huge_page, huge_page),
        ]
    finally:
        region2.cleanup()


def test_pin_mmap_region_paces_and_caps_chunks(iid, host_register, monkeypatch):
    """Paced pinning sleeps after each registration for pace x its duration,
    and max_chunk_bytes caps chunks at whole rows."""
    register, _ = host_register
    clock = iter(range(10**6))
    sleeps: list[float] = []
    fake_time = SimpleNamespace(
        monotonic=lambda: next(clock) / 1000, sleep=sleeps.append
    )
    monkeypatch.setattr(gpu_worker, "time", fake_time)
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        gpu_worker.pin_mmap_region(region, max_chunk_bytes=4 * PAGE_SIZE, pace=2.0)
        assert [c.args[1] for c in register.call_args_list] == [3 * PAGE_SIZE] * 5
        assert sleeps == pytest.approx([0.002] * 5)


def test_pin_mmap_region_worker_slot_only_registers_own_slots(
    iid, host_register, monkeypatch
):
    """Rank 1's 1.5-page slot in 4-page rows registers pages [1, 3) of each row."""
    register, _ = host_register
    populate = MagicMock()
    monkeypatch.setattr(region_module, "_get_populate_write_fn", lambda _: populate)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=1,
        kv_bytes_per_chunk=4 * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE + PAGE_SIZE // 2,
    )
    try:
        gpu_worker.pin_mmap_region(region, worker_slot_only=True)
        base = region.base_tensor.data_ptr() + PAGE_SIZE
        assert register.call_args_list == [
            call(base + row * 4 * PAGE_SIZE, 2 * PAGE_SIZE) for row in range(3)
        ]
        assert populate.call_args_list == [
            call(region.mmap_obj, (1 + row * 4) * PAGE_SIZE, 2 * PAGE_SIZE)
            for row in range(3)
        ]
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)


def _unmapped_registration_region(num_chunks, slot_size, num_workers):
    """Describe a large region without allocating it; registration is mocked."""
    region = object.__new__(SharedOffloadRegion)
    region.rank = 1
    region.num_chunks = num_chunks
    region.page_size = PAGE_SIZE
    region.cpu_page_size = slot_size
    region._row_stride = num_workers * slot_size
    region.total_size_bytes = region.num_chunks * region._row_stride
    region._segments = [("unused", 0, region.total_size_bytes)]
    region._base = SimpleNamespace(data_ptr=lambda: 0x100000)
    region.pinned_addresses = []
    region.is_pinned = False
    return region


@pytest.mark.parametrize(
    "num_rows,slot_mib,own_slots",
    [(2, 2, False), (2, 3, True), ((1 << 16) + 1, 3, True)],
)
def test_pin_mmap_region_selects_by_savings_not_row_count(
    monkeypatch, num_rows, slot_mib, own_slots
):
    """Small savings favor whole-region calls; large row counts do not disable slots."""
    slot = slot_mib * 1024**2
    region = _unmapped_registration_region(num_rows, slot, 2)
    registrations = []

    def register(ptr, size):
        registrations.append((ptr, size))
        return True

    monkeypatch.setattr(gpu_worker, "host_register", register)
    gpu_worker.pin_mmap_region(region, worker_slot_only=True)

    assert region.is_pinned
    assert registrations == (
        [(0x100000 + (2 * row + 1) * slot, slot) for row in range(num_rows)]
        if own_slots
        else [(0x100000, region.total_size_bytes)]
    )


def test_host_registration_reuses_cudart(monkeypatch):
    """Registering and releasing multiple slots constructs one runtime wrapper."""
    cudart = MagicMock()
    cudart.cudaHostRegister.return_value = 0
    cudart.cudaHostUnregister.return_value = 0
    constructor = MagicMock(return_value=cudart)
    monkeypatch.setattr(host_register_module, "CudaRTLibrary", constructor)
    monkeypatch.setattr(
        host_register_module.current_platform, "is_cuda_alike", lambda: True
    )
    host_register_module._get_cudart.cache_clear()
    try:
        for ptr in (0x100000, 0x200000):
            assert host_register_module.host_register(ptr, PAGE_SIZE)
            host_register_module.host_unregister(ptr)
        constructor.assert_called_once_with()
        assert cudart.cudaHostRegister.call_count == 2
        assert cudart.cudaHostUnregister.call_count == 2
    finally:
        host_register_module._get_cudart.cache_clear()


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_pin_mmap_region_failure_leaves_region_pageable(iid, host_register, fail_at):
    """A failed chunk unregisters the chunks before it on the same range, so
    the region is pinned whole or not at all."""
    register, unregister = host_register
    register.side_effect = [True] * fail_at + [False]
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        gpu_worker.pin_mmap_region(region)
        base = region._base.data_ptr()
        assert not region.is_pinned
        assert region.pinned_addresses == []

    registered = [base + i * 6 * PAGE_SIZE for i in range(fail_at)]
    failed_size = min(6, 15 - 6 * fail_at) * PAGE_SIZE
    assert register.call_args_list == [
        *(call(address, 6 * PAGE_SIZE) for address in registered),
        call(base + fail_at * 6 * PAGE_SIZE, failed_size),
    ]
    assert unregister.call_args_list == [
        call(address) for address in reversed(registered)
    ]


def test_pin_mmap_region_stop_leaves_region_pageable(iid, host_register):
    register, unregister = host_register
    with _region(iid, num_chunks=5, cpu_page_size=3 * PAGE_SIZE) as region:
        gpu_worker.pin_mmap_region(region, should_stop=lambda: register.call_count == 2)
        base = region._base.data_ptr()
        assert not region.is_pinned
    assert register.call_count == 2
    assert unregister.call_args_list == [call(base + 6 * PAGE_SIZE), call(base)]


@pytest.mark.parametrize("case", ["ready", "pin_fails", "stopped"])
def test_deferred_host_setup(iid, host_register, monkeypatch, case):
    """The worker turns ready only after its region is pre-faulted and pinned."""
    register, _ = host_register
    register.return_value = case != "pin_fails"
    monkeypatch.setattr(gpu_worker, "_relax_stream_capture", lambda: None)
    monkeypatch.setattr(
        gpu_worker.torch.accelerator, "set_device_index", lambda _: None
    )
    with _region(iid, num_chunks=3, num_workers=2, rank=1, populate=False) as region:
        worker = gpu_worker.CPUOffloadingWorker.__new__(gpu_worker.CPUOffloadingWorker)
        worker._mmap_region = region
        worker._defer_host_setup = True
        worker._device = 0
        worker._prefault_shard = None
        worker._pin_memory = True
        worker._worker_slot_only = True
        worker._pin_pace = 0.0
        worker._setup_stop = threading.Event()
        worker._ready = threading.Event()
        if case == "stopped":
            worker._setup_stop.set()

        worker.start_deferred_setup()
        assert worker._setup_thread is not None
        worker._setup_thread.join()

        assert worker.is_ready() == region.is_pinned == (case == "ready")
        assert register.called == (case != "stopped")


def test_pin_mmap_region_when_host_register_unsupported_stays_pageable(
    iid, monkeypatch
):
    """A platform without host registration support (host_register()
    returning False) leaves the region pageable instead of failing worker
    startup."""
    monkeypatch.setattr(gpu_worker, "host_register", lambda ptr, num_bytes: False)
    with _region(iid) as region:
        gpu_worker.pin_mmap_region(region)
        assert not region.is_pinned
        assert region.pinned_addresses == []


def test_cleanup_after_create_next_worker_view_releases_mmap(iid):
    """cleanup() must close the mmap even after create_next_worker_view was called.
    create_next_worker_view returns a view that shares storage with _base; both must be
    released before mmap.close() can succeed."""
    r = _make_region(iid)
    mmap_obj = r.mmap_obj  # captured before cleanup() clears it
    assert mmap_obj is not None

    t = r.create_next_worker_view(PAGE_SIZE)
    del t

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after releasing the tensor"


# ---------------------------------------------------------------------------
# _wait_for_file_size
# ---------------------------------------------------------------------------


def test_wait_for_file_size_already_large_enough(tmp_path):
    """_wait_for_file_size must return immediately when file is already big enough."""
    fd = os.open(str(tmp_path / "ready.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, PAGE_SIZE)
        start = time.monotonic()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)
        assert time.monotonic() - start < 0.5
    finally:
        os.close(fd)


def test_wait_for_file_size_waits_for_grow(tmp_path):
    """_wait_for_file_size must return once a background thread grows the file."""
    fd = os.open(str(tmp_path / "grow.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:

        def grow():
            time.sleep(0.05)
            os.ftruncate(fd, PAGE_SIZE)

        t = threading.Thread(target=grow)
        t.start()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)  # must not raise
        t.join()
    finally:
        os.close(fd)


def test_wait_for_file_size_timeout(tmp_path):
    """_wait_for_file_size must raise TimeoutError when the file never grows."""
    fd = os.open(str(tmp_path / "stuck.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        with pytest.raises(TimeoutError):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=0.1)
    finally:
        os.close(fd)


@pytest.mark.skip_global_cleanup
def test_wait_for_file_size_rejects_unlinked_file(tmp_path):
    if sys.platform == "win32":
        # An abandoned creation lock is Windows' failed-creator signal.
        api = _native_api()
        name = _backing_name(str(uuid.uuid4()))
        mutex = api.CreateMutexW(None, False, name + ".init")
        assert mutex
        acquired = []

        def abandon():
            acquired.append(api.WaitForSingleObject(mutex, 1000))

        thread = threading.Thread(target=abandon)
        thread.start()
        thread.join(timeout=5)
        try:
            assert not thread.is_alive() and acquired == [0]
            from vllm.v1.kv_offload.cpu.windows_mmap import WindowsSharedMapping

            with pytest.raises(RuntimeError, match="creator exited"):
                WindowsSharedMapping([(name, 0, PAGE_SIZE)])
            assert not _backing_exists(name)
        finally:
            api.CloseHandle(mutex)
        return
    path = tmp_path / "unlinked.mmap"
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.unlink(path)
        with pytest.raises(RuntimeError, match="creator failed"):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=1.0)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Constructor — capacity validation
# ---------------------------------------------------------------------------


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(
    sys.platform != "win32" and not os.path.isdir("/dev/shm"),
    reason="requires shared memory",
)
def test_creator_memory_check_runs_only_for_creator(iid):
    checked_sizes: list[int] = []
    creator = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        creator_memory_check=checked_sizes.append,
    )
    joiner: SharedOffloadRegion | None = None
    try:
        joiner = SharedOffloadRegion(
            engine_id=iid,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            creator_memory_check=checked_sizes.append,
        )
        assert checked_sizes == [4 * PAGE_SIZE]
    finally:
        if joiner is not None:
            joiner.cleanup()
        creator.cleanup()
        _cleanup_file(creator.mmap_path)


@pytest.mark.parametrize("numa_node", [None, 0] if sys.platform == "win32" else [None])
def test_insufficient_space_raises_clear_error(monkeypatch, numa_node):
    """A failed creator capacity check must clean up and give a clear error."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    if sys.platform == "win32":
        from vllm.v1.kv_offload.cpu import windows_mmap

        monkeypatch.setattr(windows_mmap, "preferred_numa_node", lambda: numa_node)

        def exhausted(*args):
            ctypes.set_last_error(1455)  # ERROR_COMMITMENT_LIMIT
            return 0

        _mock_windows_section_creation(monkeypatch, exhausted)
        with pytest.raises(OSError) as error:
            _make_region(engine_id)
        assert error.value.winerror == 1455
        assert not _backing_exists(_backing_name(engine_id))
        return
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    mock_open = MagicMock(return_value=9999)
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    monkeypatch.setattr(region.os, "open", mock_open)
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    mock_check = MagicMock(
        side_effect=RuntimeError("Insufficient space in /dev/shm: 30 GB required.")
    )
    monkeypatch.setattr(
        region,
        "check_shm_free_space",
        mock_check,
    )

    with pytest.raises(RuntimeError, match="Insufficient space"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
        )

    mock_unlink.assert_called_once_with(mmap_path)
    mock_close.assert_called_once_with(9999)
    mock_check.assert_called_once_with(
        4 * PAGE_SIZE,
        shm_path="/dev/shm",
        allocation_name="CPU KV offload shared region in /dev/shm",
    )


def test_ftruncate_failure_cleans_up_creator(monkeypatch):
    """A failed creator ftruncate must close and unlink before re-raising."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    if sys.platform == "win32":
        monkeypatch.setattr(
            _native_api(),
            "VirtualAlloc2",
            MagicMock(side_effect=OSError("reservation failed")),
        )
        with pytest.raises(OSError, match="reservation failed"):
            _make_region(engine_id)
        assert not _backing_exists(_backing_name(engine_id))
        return
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    monkeypatch.setattr(region.os, "open", MagicMock(return_value=9999))
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    monkeypatch.setattr(region, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(
        region.os,
        "ftruncate",
        MagicMock(side_effect=OSError("ftruncate failed")),
    )

    with pytest.raises(OSError, match="ftruncate failed"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
        )

    mock_unlink.assert_called_once_with(mmap_path)
    mock_close.assert_called_once_with(9999)


# ---------------------------------------------------------------------------
# Unlink-after-barrier — leak immunity to hard kills
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_segments", [1, 3])
@pytest.mark.parametrize("export_kind", ["ctypes", "torch", "numpy", "memoryview"])
def test_cleanup_keeps_region_mapped_while_buffers_are_exported(
    iid, monkeypatch, num_segments, export_kind
):
    """A native user's buffer export must block unmapping -- unmapping under it
    would let the NIC write into reused address space. The pathname still goes."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=8,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=num_segments,
    )
    if export_kind == "ctypes":
        export = ctypes.c_char.from_buffer(_raw_buffer(region.mmap_obj))
    elif export_kind == "torch":
        import torch

        export = torch.frombuffer(_raw_buffer(region.mmap_obj), dtype=torch.uint8)
    elif export_kind == "numpy":
        import numpy as np

        export = np.frombuffer(_raw_buffer(region.mmap_obj), dtype=np.uint8)
    else:
        export = _raw_buffer(region.mmap_obj)[1:]
    try:
        region.cleanup()
        assert region.mmap_obj is not None and not region.mmap_obj.closed
        assert not _backing_exists(region.mmap_path), "name must still go"
        assert region.mmap_obj[0:1] == b"\x00", "mapping must stay readable"
    finally:
        del export
        region.mmap_obj.close()  # type: ignore[union-attr]
        _cleanup_file(region.mmap_path)


def test_private_region_unlinked_once_mapped(iid):
    """A private region has no joiners, so its name is dropped without a
    barrier while the mapping stays valid."""
    path = _backing_name(iid)

    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        private=True,
    )
    try:
        assert not _backing_exists(path)
        assert region._creator is False, "nothing left for cleanup() to unlink"
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert _raw_buffer(region.mmap_obj)[0] == 7
        if sys.platform == "win32":
            other = SharedOffloadRegion(
                engine_id=iid,
                num_chunks=4,
                rank=0,
                kv_bytes_per_chunk=PAGE_SIZE,
                cpu_page_size=PAGE_SIZE,
                private=True,
            )
            try:
                assert other.base_tensor.count_nonzero().item() == 0
            finally:
                other.cleanup()
        del t
    finally:
        region.cleanup()
        _cleanup_file(path)


def test_backing_file_unlinked_after_barrier(iid):
    """The file must exist until the barrier releases (late joiners need the
    name) and be gone right after, so no exit path can leak it."""
    path = _backing_name(iid)
    seen_at_barrier = []

    region = _make_region(
        iid, barrier=lambda: seen_at_barrier.append(_backing_exists(path))
    )
    try:
        assert seen_at_barrier == [True], "file must exist during rendezvous"
        assert not _backing_exists(path), "name must be dropped after the barrier"
        assert region._creator is False, "nothing left for cleanup() to unlink"
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert _raw_buffer(region.mmap_obj)[0] == 7, "mapping must stay valid"
        del t
    finally:
        region.cleanup()
        _cleanup_file(path)


@pytest.mark.parametrize("populate_shard", [None, (0, 1)])
def test_barrier_failure_unlinks_creator_and_raises(iid, populate_shard):
    """A failed rendezvous must remove the creator's file and re-raise, not
    leave a stub that wedges the next start in _wait_for_file_size."""
    path = _backing_name(iid)
    with pytest.raises(RuntimeError, match="peer died"):
        _make_region(
            iid,
            barrier=MagicMock(side_effect=RuntimeError("peer died")),
            populate_shard=populate_shard,
        )
    assert not _backing_exists(path)


@pytest.mark.parametrize("replicated", [False, True])
def test_mp_barrier_unlinks_file_and_survives_sigkill(iid, replicated):
    """With a real cross-process barrier every worker maps one shared inode,
    the name is gone while they run, and SIGKILL leaks nothing."""
    num_workers = 2
    path = _backing_name(iid)
    ctx = get_mp_context()
    barrier = ctx.Barrier(num_workers)
    done_queue = ctx.Queue()
    hold_event = ctx.Event()
    procs = [
        ctx.Process(
            target=_mp_barrier_construct_and_hold,
            args=(
                iid,
                rank,
                num_workers,
                barrier,
                rank + 1,
                done_queue,
                hold_event,
                replicated,
            ),
        )
        for rank in range(num_workers)
    ]
    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(num_workers)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        if sys.platform != "win32":
            assert len({r["inode"] for r in results}) == 1, (
                "workers split onto two files"
            )
        assert not any(r["path_exists"] for r in results)
        assert all(r["contents_match"] for r in results)
        assert sum(r["populate_calls"] for r in results) == num_workers
        assert not _backing_exists(path)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert not _backing_exists(path), "hard termination must not leak the backing"
    with _region(iid) as restarted:
        assert restarted._creator is True, "restart must be able to create anew"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows mapping views")
def test_hisparse_registrations_fit_one_windows_view(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.v1.hisparse import runtime

    stride = 2 << 20
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", stride)
    group = SimpleNamespace(rank_in_group=0, barrier=lambda: None)
    monkeypatch.setattr(runtime, "get_tp_group", lambda: group)
    monkeypatch.setattr(runtime, "get_tensor_model_parallel_rank", lambda: 0)
    registrations = []

    def register(tensor):
        registrations.append((tensor.data_ptr(), tensor.nbytes))

    monkeypatch.setattr(runtime, "pin_tensor", register)
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    pinned, region = runtime.allocate_hisparse_host_pools(
        config, [4 * stride], 4, stride
    )
    try:
        view = _windows_memory_info(region.base_tensor.data_ptr())
        assert view.size == 4 * stride
        assert registrations
        for address, size in registrations:
            assert view.base <= address < address + size <= view.base + view.size
    finally:
        pinned.clear()
        region.cleanup()


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
@pytest.mark.parametrize("local_world_size", [4, 2])
def test_mp_hisparse_host_pool_is_shared_per_node(iid, local_world_size):
    """TP ranks map one HiSparse host pool per node, created, fully populated
    by that node's ranks and written by its leader; SIGKILL leaks none."""
    tp_size = 4
    num_nodes = tp_size // local_world_size
    ctx = get_mp_context()
    barrier = ctx.Barrier(tp_size)
    done_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_hisparse_allocate_and_hold,
            args=(iid, rank, local_world_size, barrier, done_queue),
        )
        for rank in range(tp_size)
    ]

    def leaked_files() -> list[str]:
        return [f for f in os.listdir("/dev/shm") if f"hisparse_{iid}_" in f]

    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(tp_size)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        nodes: dict[int, list[dict]] = {}
        for r in results:
            nodes.setdefault(r["leader"], []).append(r)
        assert sorted(nodes) == list(range(0, tp_size, local_world_size))
        assert len({r["inode"] for r in results}) == num_nodes
        for node in nodes.values():
            assert len({r["inode"] for r in node}) == 1
            covered = sorted(span for r in node for span in r["populated"])
            assert sum(length for _, length in covered) == node[0]["total_size"]
            assert covered[0][0] == 0
        assert all(r["contents_match"] for r in results)
        assert not any(r["path_exists"] for r in results)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert leaked_files() == [], "SIGKILL must not leak the files"


@pytest.mark.parametrize(
    "failure_phase,populate_shard",
    [("shm", None), ("memory", None)]
    + [
        (phase, (0, 1))
        for phase in ("shm", "memory", "probe", "population", "population_view")
    ],
)
def test_setup_failure_before_barrier_releases_peers(
    iid, monkeypatch, failure_phase, populate_shard
):
    """A worker that dies before the rendezvous must still arrive at the
    barrier, or its peers block in the collective until it times out."""
    failure = MagicMock(side_effect=ValueError("setup failed"))
    memory_check = failure if failure_phase == "memory" else None
    if failure_phase == "shm":
        if sys.platform == "win32":
            _mock_windows_section_creation(monkeypatch, failure)
        else:
            monkeypatch.setattr(region_module, "check_shm_free_space", failure)
    elif failure_phase in ("probe", "population", "population_view"):

        def populate(mm, offset, length):
            failure(_raw_buffer(mm) if failure_phase == "population_view" else None)

        monkeypatch.setattr(
            region_module,
            "_get_populate_write_fn",
            failure if failure_phase == "probe" else lambda mm: populate,
        )
    path = _backing_name(iid)
    seen_at_barrier = []
    barrier = MagicMock(
        side_effect=lambda: seen_at_barrier.append(_backing_exists(path))
    )

    with pytest.raises(ValueError, match="setup failed"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=barrier,
            creator_memory_check=memory_check,
            populate_shard=populate_shard,
        )

    assert barrier.call_count == (2 if populate_shard is not None else 1)
    assert seen_at_barrier == (
        [False] * barrier.call_count
        if failure_phase in ("shm", "memory")
        else [True, False]
    )


def test_mmap_failure_unlinks_creator_before_releasing_peers(iid, monkeypatch):
    """A creator that fails after sizing the file must drop it before arriving
    at the barrier, so the next start does not land on a stale file."""
    path = _backing_name(iid)
    failure = MagicMock(side_effect=OSError("mmap"))
    if sys.platform == "win32":
        monkeypatch.setattr(_native_api(), "MapViewOfFile3", failure)
    else:
        monkeypatch.setattr("mmap.mmap", failure)
    seen_at_barrier = []

    with pytest.raises(OSError, match="mmap"):
        _make_region(iid, barrier=lambda: seen_at_barrier.append(_backing_exists(path)))

    assert seen_at_barrier == [False], "file must be gone before peers release"


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_segmented_mmap_failure_unlinks_creator_before_releasing_peers(
    iid, monkeypatch, fail_at
):
    """A creator that fails while mapping any segment must release all segments
    and placeholders before arriving at the barrier."""
    path = _backing_name(iid)
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    attempted = []
    if sys.platform == "win32":
        original = _native_api().MapViewOfFile3

        def mapping(*args):
            attempted.append(args[2])
            if len(attempted) == fail_at + 1:
                raise OSError("mmap")
            return original(*args)

        monkeypatch.setattr(_native_api(), "MapViewOfFile3", mapping)
    else:
        original = region_module._libc_mmap()

        def mapping(*args):
            attempted.append(args[0])
            if len(attempted) == fail_at + 1:
                ctypes.set_errno(errno.ENOMEM)
                return ctypes.c_void_p(-1).value
            return original(*args)

        monkeypatch.setattr(region_module, "_libc_mmap", lambda: mapping)
    seen_at_barrier = []

    with pytest.raises(OSError):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=5,
            rank=0,
            kv_bytes_per_chunk=2 * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=3,
            barrier=lambda: seen_at_barrier.append(_backing_exists(path)),
        )

    assert seen_at_barrier == [False], "file must be gone before peers release"
    assert len(attempted) == fail_at + 1
    assert not any(_backing_exists(name) for name in (path, path + ".1", path + ".2"))
    if sys.platform == "win32":
        assert _windows_memory_info(attempted[0]).state == 0x10000  # MEM_FREE


@pytest.mark.parametrize("failure_phase", ["shm", "population"])
def test_barrier_release_failure_keeps_original_error(iid, monkeypatch, failure_phase):
    """When releasing the peers fails too, the setup error that explains the
    failure must be the one that propagates."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    failure = MagicMock(side_effect=RuntimeError("setup failed"))
    if failure_phase == "shm":
        if sys.platform == "win32":
            _mock_windows_section_creation(monkeypatch, failure)
        else:
            monkeypatch.setattr(region, "check_shm_free_space", failure)
    else:
        monkeypatch.setattr(region, "_get_populate_write_fn", lambda mm: failure)

    barrier = MagicMock(
        side_effect=[None, TimeoutError("barrier")]
        if failure_phase == "population"
        else TimeoutError("barrier")
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        _make_region(
            iid,
            barrier=barrier,
            populate_shard=(0, 1) if failure_phase == "population" else None,
        )

    assert barrier.call_count == (2 if failure_phase == "population" else 1)
    assert not _backing_exists(_backing_name(iid))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows mapping internals")
def test_windows_mapping_runs_view_map_outside_creation_lock(iid, monkeypatch):
    """MapViewOfFile3 must run after releasing the named creation mutex so
    joining workers map views concurrently."""
    api = _native_api()
    original_map = api.MapViewOfFile3
    mutex_name = _backing_name(iid) + ".init"
    lock_free_during_map: list[bool] = []

    def check_lock_released(*args):
        result: list[bool] = []

        def probe():
            handle = api.CreateMutexW(None, False, mutex_name)
            try:
                status = api.WaitForSingleObject(handle, 0)
                if status == 0:
                    api.ReleaseMutex(handle)
                    result.append(True)
                else:
                    result.append(False)
            finally:
                api.CloseHandle(handle)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=5)
        lock_free_during_map.append(result == [True])
        return original_map(*args)

    monkeypatch.setattr(api, "MapViewOfFile3", check_lock_released)
    region = _make_region(iid)
    try:
        assert lock_free_during_map == [True]
    finally:
        region.cleanup()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NUMA placement")
def test_windows_gpu_host_node_selection(monkeypatch):
    from vllm.v1.kv_offload.cpu import windows_mmap

    query = MagicMock(return_value=2)
    monkeypatch.setattr(windows_mmap, "cuda_device_attribute", query)
    monkeypatch.setattr(windows_mmap, "numa_node_has_cpus", lambda n: n in (0, 2))
    monkeypatch.setattr(windows_mmap, "_numa_highest_node", lambda: 0)
    assert windows_mmap.preferred_numa_node(1) is None
    query.assert_not_called()
    assert windows_mmap.cuda_host_numa_node(1) == 2
    query.assert_called_once_with(1, "CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID")
    query.return_value = 8
    assert windows_mmap.cuda_host_numa_node(1) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NUMA placement")
def test_windows_cuda_numa_fallback(monkeypatch):
    pytest.importorskip("vllm._C_stable_libtorch")
    from vllm.platforms.cuda import NvmlCudaPlatform
    from vllm.v1.kv_offload.cpu import windows_mmap

    query = MagicMock(side_effect=[2, None])
    fallback = MagicMock(return_value=0)
    monkeypatch.setattr(windows_mmap, "cuda_host_numa_node", query)
    monkeypatch.setattr(NvmlCudaPlatform, "_get_nvml_numa_node", fallback)
    assert NvmlCudaPlatform.get_device_numa_node(1) == 2
    fallback.assert_not_called()
    assert NvmlCudaPlatform.get_device_numa_node(1) == 0
    fallback.assert_called_once_with(1)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CUDA attributes")
def test_cuda_attribute_retries_after_driver_failure(monkeypatch):
    from vllm.v1.kv_offload.cpu import windows_mmap

    driver = SimpleNamespace(
        CUdevice_attribute=SimpleNamespace(TEST_ATTR=1),
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        cuInit=MagicMock(side_effect=[(1,), (0,)]),
        cuDeviceGet=lambda index: (0, index),
        cuDeviceGetAttribute=lambda attr, device: (0, 0),
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    monkeypatch.setattr(windows_mmap, "_cuda_attributes", {})
    query = windows_mmap.cuda_device_attribute
    assert query(42, "TEST_ATTR") is None
    assert query(42, "TEST_ATTR") == 0
    assert query(42, "TEST_ATTR") == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NUMA placement")
def test_windows_numa_node_placement_and_validation(iid, monkeypatch):
    """Windows NUMA placement maps sections on a valid node and rejects
    invalid or negative node IDs."""
    from vllm.v1.kv_offload.cpu import windows_mmap

    assert windows_mmap.numa_node_has_cpus(0) is True
    assert windows_mmap.numa_node_has_cpus(9999) is False

    api = _native_api()
    numa_calls: list[int] = []
    original_numa_create = api.CreateFileMappingNumaW

    def record_numa_create(*args):
        numa_calls.append(args[-1])
        return original_numa_create(*args)

    monkeypatch.setattr(api, "CreateFileMappingNumaW", record_numa_create)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=2,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        numa_node=0,
    )
    try:
        assert numa_calls == [0]
        assert isinstance(region.mmap_obj, windows_mmap.WindowsSharedMapping)
        assert region.mmap_obj.numa_node == 0
        view = region.create_next_worker_view(PAGE_SIZE)
        view.fill_(11)
        assert (view == 11).all()
        del view
    finally:
        region.cleanup()

    with pytest.raises(ValueError, match="Invalid NUMA node"):
        SharedOffloadRegion(
            engine_id=f"{iid}-neg",
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            numa_node=-1,
        )

    with pytest.raises(OSError):
        SharedOffloadRegion(
            engine_id=f"{iid}-bad",
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            numa_node=9999,
        )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows parallel prefault")
def test_windows_parallel_prefault_faults_target_pages_and_preserves_bytes(
    iid, monkeypatch
):
    """Windows parallel prefaulting coalesces contiguous slots, faults every
    target page, leaves pages outside the range unfaulted, and preserves bytes."""
    # Lower the threshold so the test exercises the parallel path quickly.
    monkeypatch.setattr(
        region_module, "_WINDOWS_PARALLEL_POPULATE_MIN_BYTES", 8 * PAGE_SIZE
    )
    pool_workers: list[int] = []
    import concurrent.futures

    real_pool = concurrent.futures.ThreadPoolExecutor

    def spy_pool(*args, **kwargs):
        pool_workers.append(kwargs.get("max_workers", args[0] if args else 0))
        return real_pool(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", spy_pool)
    # 1) Single-worker private region coalesces all 16 chunks into one range.
    priv = SharedOffloadRegion(
        engine_id=f"{iid}-priv",
        num_chunks=16,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        private=True,
        populate=False,
    )
    try:
        assert priv.prefault_ranges() == [(0, 16 * PAGE_SIZE)]
        # Pre-write sentinel bytes at the start of pages 0, 5, 11.
        buf = _raw_buffer(priv.mmap_obj)
        buf[0] = 0x5A
        buf[5 * PAGE_SIZE] = 0xA5
        buf[11 * PAGE_SIZE] = 0x3C
        # Prefault only the first 12 pages via the parallel path.
        priv.prefault(0, 12 * PAGE_SIZE)
        assert pool_workers and pool_workers[-1] >= 2
        res = _page_residency(priv.mmap_obj, 16 * PAGE_SIZE)
        assert all(res[:12]), "all target pages must be resident"
        assert not any(res[12:]), "pages outside target range must stay unfaulted"
        assert buf[0] == 0x5A
        assert buf[5 * PAGE_SIZE] == 0xA5
        assert buf[11 * PAGE_SIZE] == 0x3C
    finally:
        priv.cleanup()

    # 2) Multi-worker strided ranked region faults only this rank's slots.
    strided = SharedOffloadRegion(
        engine_id=f"{iid}-strided",
        num_chunks=10,
        rank=1,
        kv_bytes_per_chunk=2 * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        populate=True,
    )
    try:
        assert len(pool_workers) >= 2 and pool_workers[-1] >= 2
        res = _page_residency(strided.mmap_obj, strided.total_size_bytes)
        expected = [i % 2 == 1 for i in range(20)]
        assert res == expected
    finally:
        strided.cleanup()
