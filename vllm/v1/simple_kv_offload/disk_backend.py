# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disk I/O backend for GPU<->NVMe block transfers via pinned staging buffers.

Uses separate IO threads for store and load so that loads (latency-critical)
never block behind stores (background work). Each thread owns its own pinned
staging buffers to avoid contention.
"""

from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import pin_tensor
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)

O_DIRECT = getattr(os, "O_DIRECT", 0)
_ALIGNMENT = 4096


if sys.platform == "win32":
    import _winapi
    import ctypes
    import msvcrt
    from ctypes import wintypes

    from vllm.utils.host_memory import unpin_tensor

    def _open_windows_file(path: str, use_page_cache: bool) -> int:
        # CREATE_NEW refuses existing links; delete on close even after a crash.
        flags = 0x04000000 | _winapi.FILE_FLAG_OVERLAPPED
        if not use_page_cache:
            flags |= 0x20000000  # FILE_FLAG_NO_BUFFERING
        handle = _winapi.CreateFile(
            path, _winapi.GENERIC_READ | _winapi.GENERIC_WRITE, 0, 0, 1, flags, 0
        )
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        except OSError:
            _winapi.CloseHandle(handle)
            raise

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateEventW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    _kernel.CreateEventW.restype = wintypes.HANDLE
    _kernel.SetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel.SetFileInformationByHandle.restype = wintypes.BOOL
    for _fn in (_kernel.ReadFile, _kernel.WriteFile):
        _fn.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(_Overlapped),
        ]
        _fn.restype = wintypes.BOOL
    _kernel.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_Overlapped),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    _kernel.GetOverlappedResult.restype = wintypes.BOOL

    def _set_windows_file_size(fd: int, size: int) -> None:
        # The CRT's ftruncate uses synchronous writes on extension, which
        # are invalid for an overlapped handle.
        eof = ctypes.c_int64(size)
        if not _kernel.SetFileInformationByHandle(
            msvcrt.get_osfhandle(fd), 6, ctypes.byref(eof), ctypes.sizeof(eof)
        ):  # FileEndOfFileInfo
            raise ctypes.WinError(ctypes.get_last_error())

    def _windows_io(fd: int, view: memoryview, offset: int, write: bool) -> int:
        """Wait only for this operation; concurrent I/O has its own offset and event."""
        if not 0 <= offset < 1 << 63 or view.nbytes > 0xFFFFFFFF:
            raise OverflowError("Disk KV range exceeds Win32 file I/O limits")
        handle = msvcrt.get_osfhandle(fd)
        op = _kernel.WriteFile if write else _kernel.ReadFile
        buf = ctypes.c_char.from_buffer(view)
        count = wintypes.DWORD()
        ov = _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        ov.hEvent = _kernel.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not op(handle, ctypes.byref(buf), view.nbytes, None, ctypes.byref(ov)):
                error = ctypes.get_last_error()
                if error != _winapi.ERROR_IO_PENDING:
                    raise ctypes.WinError(error)
            if not _kernel.GetOverlappedResult(
                handle, ctypes.byref(ov), ctypes.byref(count), True
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            return count.value
        finally:
            _winapi.CloseHandle(ov.hEvent)


def _alloc_aligned(num_slots: int, bpb: int) -> torch.Tensor:
    """Allocate a staging buffer whose base address is O_DIRECT aligned.

    The CPU allocator only guarantees 64-byte alignment, so over-allocate by
    one alignment unit and return an aligned view. The view keeps the backing
    storage alive.
    """
    nbytes = num_slots * bpb
    raw = torch.zeros(nbytes + _ALIGNMENT, dtype=torch.int8, device="cpu")
    offset = -raw.data_ptr() % _ALIGNMENT
    return raw[offset : offset + nbytes].view(num_slots, bpb)


class DiskBackend:
    """Async disk offload backend with pipelined GPU DMA and interleaved IO.

    Architecture:
    - Separate coordinator threads for store and load (never block each other)
    - Interleaved pipeline: DMA slot N while preadv/pwritev slot N-1
    - O_DIRECT by default; page cache is opt-in via use_page_cache

    Same launch_copy interface as DmaCopyBackend so the worker can swap
    backends without changing calling code.
    """

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._store_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._load_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._store_thread: threading.Thread | None = None
        self._load_thread: threading.Thread | None = None
        self._shutdown: bool = False
        self._fd: int = -1
        self._disk_path: str = ""
        self._total_block_bytes: int = 0
        self._store_buffer_caches: dict[str, torch.Tensor] = {}
        self._load_buffer_caches: dict[str, torch.Tensor] = {}
        self._store_slot_views: list[list[memoryview]] = []
        self._load_slot_views: list[list[memoryview]] = []
        self._per_tensor_bpb: list[int] = []
        self._tensor_names: list[str] = []
        if sys.platform == "win32":
            self._error: Exception | None = None
            self._pinned: list[torch.Tensor] = []
            self._store_slots: list[BatchMemcpyParams] = []
            self._load_slots: list[BatchMemcpyParams] = []

    if sys.platform == "win32":

        def _windows_slots(
            self, gpu: dict[str, torch.Tensor], stream: torch.cuda.Stream, store: bool
        ) -> list[BatchMemcpyParams]:
            # DMA into one aligned block per slot. Each layer has its own
            # base within the block, so no CPU packing copy is needed.
            blocks = _alloc_aligned(self._num_buffer_slots, self._total_block_bytes)
            pin_tensor(blocks)
            self._pinned.append(blocks)
            views = self._store_slot_views if store else self._load_slot_views
            slots = []
            for block in blocks:
                parts = block.split(self._per_tensor_bpb)
                cpu = {name: part.view(1, -1) for name, part in zip(gpu, parts)}
                views.append([memoryview(block.numpy())])
                if store:
                    slots.append(
                        build_params(
                            gpu,
                            cpu,
                            stream,
                            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                        )
                    )
                else:
                    slots.append(
                        build_params(
                            cpu,
                            gpu,
                            stream,
                            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
                        )
                    )
            return slots

        def _windows_loop(
            self, device: torch.device, stream: torch.cuda.Stream, store: bool
        ) -> None:
            try:
                loop = self._store_loop if store else self._load_loop
                loop(device, stream)
            except Exception as exc:
                logger.exception("Disk KV %s failed", "store" if store else "load")
                self._error = exc.with_traceback(None)

        def check_error(self) -> None:
            if self._error is not None:
                raise RuntimeError(
                    f"Disk KV transfer failed: {self._error}"
                ) from self._error

        def _shutdown_windows(self) -> None:
            if not self._shutdown:
                self._shutdown = True
                self._store_queue.put(None)
                self._load_queue.put(None)
            for thread in (self._store_thread, self._load_thread):
                if thread is not None and thread.ident is not None:
                    thread.join(timeout=10.0)
                    if thread.is_alive():
                        logger.warning(
                            "Disk KV shutdown timed out; retaining active resources"
                        )
                        return
            if self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    logger.warning("Failed to close disk KV file", exc_info=True)
                self._fd = -1
            if self._error is not None and self._pinned:
                # I/O failure can interrupt the double-buffered DMA drain.
                for stream in (self._store_stream, self._load_stream):
                    if stream is not None:
                        try:
                            stream.synchronize()
                        except RuntimeError:
                            logger.warning("Failed to drain disk KV DMA", exc_info=True)
            for tensor in reversed(self._pinned):
                try:
                    unpin_tensor(tensor)
                except (RuntimeError, OSError):
                    logger.warning("Failed to unpin disk KV buffer", exc_info=True)
            self._pinned.clear()
            self._store_slot_views.clear()
            self._load_slot_views.clear()
            self._store_slots.clear()
            self._load_slots.clear()

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        disk_path: str,
        num_disk_slots: int,
        total_block_bytes: int,
        num_buffer_slots: int = 2,
        use_page_cache: bool = False,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream
        self._total_block_bytes = total_block_bytes
        self._num_buffer_slots = num_buffer_slots
        self._tensor_names = list(gpu_caches.keys())
        self._per_tensor_bpb = [
            t.stride(0) * t.element_size() for t in gpu_caches.values()
        ]

        # The stride alignment is an O_DIRECT kernel-DMA requirement; buffered
        # I/O through the page cache has no alignment constraint.
        if not use_page_cache:
            assert total_block_bytes % _ALIGNMENT == 0, (
                f"total_block_bytes={total_block_bytes} not aligned to {_ALIGNMENT}"
            )

        if sys.platform == "win32":
            if self._shutdown or self._fd >= 0:
                raise RuntimeError("Disk backend cannot be initialized twice")
            with contextlib.ExitStack() as rollback:
                rollback.callback(self.shutdown)
                self._store_slots = self._windows_slots(gpu_caches, store_stream, True)
                self._load_slots = self._windows_slots(gpu_caches, load_stream, False)
                os.makedirs(os.path.dirname(disk_path) or ".", exist_ok=True)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(disk_path)
                self._fd = _open_windows_file(disk_path, use_page_cache)
                _set_windows_file_size(self._fd, num_disk_slots * total_block_bytes)
                self._store_thread = threading.Thread(
                    target=self._windows_loop,
                    args=(device, store_stream, True),
                    daemon=True,
                )
                self._load_thread = threading.Thread(
                    target=self._windows_loop,
                    args=(device, load_stream, False),
                    daemon=True,
                )
                self._store_thread.start()
                self._load_thread.start()
                rollback.pop_all()
            return

        # Separate buffer pools for store and load threads
        self._store_buffer_caches = {}
        self._load_buffer_caches = {}
        for name, gpu_t in gpu_caches.items():
            bpb = gpu_t.stride(0) * gpu_t.element_size()
            store_buf = _alloc_aligned(num_buffer_slots, bpb)
            pin_tensor(store_buf)
            self._store_buffer_caches[name] = store_buf
            load_buf = _alloc_aligned(num_buffer_slots, bpb)
            pin_tensor(load_buf)
            self._load_buffer_caches[name] = load_buf

        # Pre-built iovec views per slot (avoid per-transfer .numpy() calls)
        self._store_slot_views = [
            [
                memoryview(self._store_buffer_caches[name][slot].numpy())
                for name in self._tensor_names
            ]
            for slot in range(num_buffer_slots)
        ]
        self._load_slot_views = [
            [
                memoryview(self._load_buffer_caches[name][slot].numpy())
                for name in self._tensor_names
            ]
            for slot in range(num_buffer_slots)
        ]

        self._store_params = build_params(
            gpu_caches,
            self._store_buffer_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            self._load_buffer_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        os.makedirs(os.path.dirname(disk_path) or ".", exist_ok=True)
        # Slot contents never outlive the process, so unlink then O_EXCL rather
        # than reopening: a pre-existing file would otherwise keep its own
        # (possibly world-readable) mode, and blocks may encode user prompts.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(disk_path)
        # O_DIRECT by default: page cache would consume the very host DRAM this
        # backend exists to conserve, and doubles the copy on the store path.
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        if not use_page_cache:
            flags |= O_DIRECT
        self._fd = os.open(disk_path, flags, 0o600)
        self._disk_path = disk_path
        os.ftruncate(self._fd, num_disk_slots * total_block_bytes)

        logger.info(
            "DiskBackend: path=%s, slots=%d, total=%.2f GB, buf=%dx%d bytes"
            " (page_cache=%s)",
            disk_path,
            num_disk_slots,
            (num_disk_slots * total_block_bytes) / (1024**3),
            num_buffer_slots,
            total_block_bytes,
            use_page_cache,
        )

        self._store_thread = threading.Thread(
            target=self._store_loop,
            args=(device, store_stream),
            daemon=True,
        )
        self._load_thread = threading.Thread(
            target=self._load_loop,
            args=(device, load_stream),
            daemon=True,
        )
        self._store_thread.start()
        self._load_thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        if sys.platform == "win32":
            self.check_error()
            if self._shutdown:
                raise RuntimeError("Disk backend is shut down")
        q = self._store_queue if is_store else self._load_queue
        q.put((src_blocks, dst_blocks, event_idx, events_list, wait_event))

    def shutdown(self) -> None:
        if sys.platform == "win32":
            self._shutdown_windows()
            return
        if self._shutdown:
            return
        self._shutdown = True
        self._store_queue.put(None)
        self._load_queue.put(None)
        if self._store_thread is not None:
            self._store_thread.join(timeout=10.0)
        if self._load_thread is not None:
            self._load_thread.join(timeout=10.0)
        if self._fd < 0:
            return
        # Slot contents can encode user prompts, so drop the name now rather
        # than leaving them readable until the next run overwrites the file.
        # Unlinking only removes the directory entry: any thread still holding
        # the fd keeps writing to the (now anonymous) inode, which the kernel
        # frees once the last fd goes away.
        with contextlib.suppress(OSError):
            os.unlink(self._disk_path)
        # Closing under a still-running IO thread would let the fd number be
        # reused by an unrelated open(), turning its next pwritev into a write
        # into that file. Leaking one fd for the remaining process lifetime is
        # the cheaper failure.
        if any(
            t is not None and t.is_alive()
            for t in (self._store_thread, self._load_thread)
        ):
            logger.warning(
                "IO thread still running after shutdown timeout; leaking fd %d",
                self._fd,
            )
            return
        os.close(self._fd)
        self._fd = -1

    def _store_loop(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = self._store_queue.get()
            if item is None:
                return
            (src_blocks, dst_blocks, event_idx, events_list, wait_event) = item
            if wait_event is not None:
                stream.wait_event(wait_event)
            self._do_store(src_blocks, dst_blocks, stream)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))

    def _writev_slot(self, buf_slot: int, file_offset: int) -> None:
        if sys.platform == "win32":
            written = _windows_io(
                self._fd, self._store_slot_views[buf_slot][0], file_offset, True
            )
        else:
            written = os.pwritev(
                self._fd, self._store_slot_views[buf_slot], file_offset
            )
        if written < self._total_block_bytes:
            raise OSError(
                f"Short write: expected {self._total_block_bytes} bytes, "
                f"wrote {written}"
            )

    def _readv_slot(self, buf_slot: int, file_offset: int) -> None:
        if sys.platform == "win32":
            bytes_read = _windows_io(
                self._fd, self._load_slot_views[buf_slot][0], file_offset, False
            )
        else:
            bytes_read = os.preadv(
                self._fd, self._load_slot_views[buf_slot], file_offset
            )
        if bytes_read < self._total_block_bytes:
            raise OSError(
                f"Short read: expected {self._total_block_bytes} bytes, "
                f"read {bytes_read}"
            )

    def _load_loop(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = self._load_queue.get()
            if item is None:
                return
            (src_blocks, dst_blocks, event_idx, events_list, wait_event) = item
            if wait_event is not None:
                stream.wait_event(wait_event)
            self._do_load(src_blocks, dst_blocks, stream)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))

    def _do_store(
        self,
        gpu_blocks: list[int],
        disk_slots: list[int],
        stream: torch.cuda.Stream,
    ) -> None:
        """GPU -> buffer (DMA) -> disk (pwritev), interleaved double-buffer."""
        if sys.platform != "win32":
            assert self._store_params is not None
        n = self._num_buffer_slots
        # (DMA event, file offset) of the block already staged in each slot.
        pending: list[tuple[torch.Event, int] | None] = [None] * n

        for i, (gpu_blk, disk_slot) in enumerate(zip(gpu_blocks, disk_slots)):
            buf_slot = i % n
            prev = pending[buf_slot]
            if prev is not None:
                prev[0].synchronize()
                self._writev_slot(buf_slot, prev[1])

            if sys.platform == "win32":
                copy_blocks([gpu_blk], [0], self._store_slots[buf_slot])
            else:
                copy_blocks([gpu_blk], [buf_slot], self._store_params)
            ev = torch.Event()
            ev.record(stream)
            pending[buf_slot] = (ev, disk_slot * self._total_block_bytes)

        for slot, last in enumerate(pending):
            if last is not None:
                last[0].synchronize()
                self._writev_slot(slot, last[1])

    def _do_load(
        self,
        disk_slots: list[int],
        gpu_blocks: list[int],
        stream: torch.cuda.Stream,
    ) -> None:
        """Disk (preadv) -> buffer -> GPU (DMA), interleaved double-buffer."""
        if sys.platform != "win32":
            assert self._load_params is not None
        n = self._num_buffer_slots
        prev_dma_events: list[torch.Event | None] = [None] * n

        for i, (disk_slot, gpu_blk) in enumerate(zip(disk_slots, gpu_blocks)):
            buf_slot = i % n
            prev = prev_dma_events[buf_slot]
            if prev is not None:
                prev.synchronize()

            self._readv_slot(buf_slot, disk_slot * self._total_block_bytes)

            if sys.platform == "win32":
                copy_blocks([0], [gpu_blk], self._load_slots[buf_slot])
            else:
                copy_blocks([buf_slot], [gpu_blk], self._load_params)
            ev = torch.Event()
            ev.record(stream)
            prev_dma_events[buf_slot] = ev

        for ev in prev_dma_events:
            if ev is not None:
                ev.synchronize()
