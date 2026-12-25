# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import mmap
import sys

import pytest

from vllm.v1.simple_kv_offload.host_buffer import (
    alloc_host_buffer,
    parse_hugepage_size,
)

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "win32"), reason="Linux or Windows memory APIs"
)


@pytest.mark.parametrize(
    "value,expected",
    [(None, None), ("none", None), ("2MB", 2 << 20), ("1gb", 1 << 30)],
)
def test_parse_hugepage_size(value, expected):
    assert parse_hugepage_size(value) == expected


def test_parse_hugepage_size_rejects_unknown():
    with pytest.raises(ValueError, match="cpu_hugepage_block_size"):
        parse_hugepage_size("4KB")


def test_buffer_rounds_up_to_whole_pages():
    buf = alloc_host_buffer(mmap.PAGESIZE + 1)
    assert buf.nbytes == 2 * mmap.PAGESIZE


@pytest.mark.skipif(
    not hasattr(mmap, "MADV_DONTDUMP"), reason="requires MADV_DONTDUMP"
)
@pytest.mark.parametrize("hugetlb", [False, True])
def test_buffer_is_left_out_of_core_dumps(hugetlb, hugepage_with_free):
    from tests.utils import core_dumped_bytes

    page = hugepage_with_free(1) if hugetlb else None
    buf = alloc_host_buffer(3 * mmap.PAGESIZE, page)
    start = buf.data_ptr()
    assert core_dumped_bytes(start, start + buf.nbytes) == 0


def test_buffers_are_zeroed_writable_and_independent():
    first = alloc_host_buffer(mmap.PAGESIZE + 1)
    second = alloc_host_buffer(mmap.PAGESIZE + 1)
    assert first.count_nonzero().item() == 0
    first.fill_(37)
    assert (first == 37).all().item()
    assert second.count_nonzero().item() == 0


def test_hugepage_buffer_takes_pages_from_the_pool(free_hugepages, hugepage_with_free):
    if sys.platform == "win32":
        from vllm.v1.kv_offload.cpu.windows_mmap import (
            enable_lock_memory_privilege,
            large_page_minimum,
        )

        page = large_page_minimum()
        assert page == 2 << 20
        if not enable_lock_memory_privilege():
            with pytest.raises(RuntimeError, match="SeLockMemoryPrivilege"):
                alloc_host_buffer(page + 1, page)
            return
        buf = alloc_host_buffer(page + 1, page)
        assert buf.nbytes == 2 * page
        assert buf.count_nonzero().item() == 0
        buf[0] = 42
        assert buf[0].item() == 42
        return
    page = hugepage_with_free(2)
    free = free_hugepages(page)
    buf = alloc_host_buffer(page + 1, page)
    assert buf.nbytes == 2 * page
    assert free_hugepages(page) <= free - 2


@pytest.mark.parametrize("page", [2 << 20, 1 << 30])
def test_hugepage_buffer_fails_closed_when_pool_is_short(free_hugepages, page):
    if sys.platform == "win32":
        from vllm.v1.kv_offload.cpu.windows_mmap import (
            enable_lock_memory_privilege,
            large_page_minimum,
        )

        if page != large_page_minimum():
            with pytest.raises(ValueError, match="Windows only supports"):
                alloc_host_buffer(page, page)
            return
        if not enable_lock_memory_privilege():
            with pytest.raises(RuntimeError, match="SeLockMemoryPrivilege"):
                alloc_host_buffer(page, page)
            return
        # Requesting an impossibly large large-page buffer must fail closed.
        with pytest.raises(RuntimeError, match="Cannot allocate"):
            alloc_host_buffer(1 << 50, page)
        return
    free = free_hugepages(page)
    if free < 0:
        pytest.skip(f"no {page >> 20} MiB hugepage pool")
    with pytest.raises(RuntimeError, match="Cannot map"):
        alloc_host_buffer((free + 1) * page, page)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows large-page allocation")
def test_windows_large_page_allocation_and_release(monkeypatch):
    """alloc_host_buffer passes MEM_LARGE_PAGES + NUMA to VirtualAlloc2 and
    releases the allocation via VirtualFree when the tensor is collected."""
    import gc

    from vllm.v1.kv_offload.cpu import windows_mmap

    api = windows_mmap._api()
    orig_alloc = api.VirtualAlloc2
    orig_free = api.VirtualFree
    alloc_calls: list[tuple[int, int, int]] = []
    freed_bases: list[int] = []

    def fake_alloc(proc, addr, size, alloc_type, prot, ext_ptr, ext_count):
        alloc_calls.append((size, alloc_type, ext_count))
        # Mask out MEM_LARGE_PAGES so the test runs without SeLockMemoryPrivilege.
        return orig_alloc(
            proc, addr, size, alloc_type & ~0x20000000, prot, ext_ptr, ext_count
        )

    def spy_free(addr, size, free_type):
        freed_bases.append(addr)
        return orig_free(addr, size, free_type)

    monkeypatch.setattr(windows_mmap, "enable_lock_memory_privilege", lambda: True)
    monkeypatch.setattr(api, "VirtualAlloc2", fake_alloc)
    monkeypatch.setattr(api, "VirtualFree", spy_free)

    page = 2 << 20
    buf = alloc_host_buffer(page + 1, page, numa_node=0)
    base = buf.data_ptr()
    assert buf.nbytes == 2 * page
    assert alloc_calls == [(2 * page, 0x20003000, 1)]
    buf[0] = 73
    assert buf[0].item() == 73
    del buf
    gc.collect()
    assert base in freed_bases


@pytest.mark.skipif(sys.platform != "win32", reason="Windows large-page privilege")
def test_windows_large_page_fails_closed_when_privilege_missing(monkeypatch):
    """Without SeLockMemoryPrivilege, 2 MiB large-page requests fail closed
    instead of falling back to ordinary 4 KiB pages."""
    from vllm.v1.kv_offload.cpu import windows_mmap

    monkeypatch.setattr(windows_mmap, "enable_lock_memory_privilege", lambda: False)
    with pytest.raises(RuntimeError, match="SeLockMemoryPrivilege"):
        alloc_host_buffer(2 << 20, 2 << 20)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NUMA host buffer")
def test_windows_alloc_host_buffer_with_numa_node():
    buf = alloc_host_buffer(mmap.PAGESIZE + 1, numa_node=0)
    assert buf.nbytes == 2 * mmap.PAGESIZE
    assert buf.count_nonzero().item() == 0
    buf.fill_(19)
    assert (buf == 19).all().item()

    with pytest.raises(RuntimeError, match="Cannot allocate"):
        alloc_host_buffer(mmap.PAGESIZE, numa_node=9999)

