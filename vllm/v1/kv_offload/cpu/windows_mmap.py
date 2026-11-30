# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous views of named Windows sections, with exported-buffer ownership."""

import contextlib
import ctypes
import functools
import weakref
from collections.abc import Callable, Iterator
from ctypes import wintypes

from vllm.logger import init_logger

logger = init_logger(__name__)


@functools.cache
def _api():
    dll = ctypes.WinDLL("kernelbase", use_last_error=True)
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    dword = wintypes.DWORD
    handle = wintypes.HANDLE
    signatures = {
        "CreateFileMappingW": (
            [handle, pointer, dword, dword, dword, wintypes.LPCWSTR], handle
        ),
        "OpenFileMappingW": ([dword, wintypes.BOOL, wintypes.LPCWSTR], handle),
        "MapViewOfFile3": (
            [handle, handle, pointer, ctypes.c_ulonglong, size, dword, dword,
             pointer, dword], pointer
        ),
        "UnmapViewOfFile": ([pointer], wintypes.BOOL),
        "VirtualAlloc2": (
            [handle, pointer, size, dword, dword, pointer, dword], pointer
        ),
        "VirtualFree": ([pointer, size, dword], wintypes.BOOL),
        "CreateMutexW": ([pointer, wintypes.BOOL, wintypes.LPCWSTR], handle),
        "WaitForSingleObject": ([handle, dword], dword),
        "ReleaseMutex": ([handle], wintypes.BOOL),
        "CloseHandle": ([handle], wintypes.BOOL),
    }
    for name, (args, result) in signatures.items():
        function = getattr(dll, name)
        function.argtypes = args
        function.restype = result
    return dll


def _checked(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


@contextlib.contextmanager
def _creation_lock(name: str) -> Iterator[None]:
    api = _api()
    mutex = _checked(api.CreateMutexW(None, False, name + ".init"))
    acquired = False
    try:
        status = api.WaitForSingleObject(mutex, 30_000)
        acquired = status in (0, 0x80)
        if status == 0x80:
            raise RuntimeError("Offload creator exited during initialization")
        if status == 0x102:
            raise TimeoutError("Timed out waiting for offload initialization")
        if status != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        yield
    finally:
        if acquired:
            api.ReleaseMutex(mutex)
        api.CloseHandle(mutex)


def _unmap_views(views: list[int]) -> None:
    error = None
    for address in reversed(views.copy()):
        if _api().UnmapViewOfFile(address):
            views.remove(address)
        else:
            error = ctypes.WinError(ctypes.get_last_error())
    if error is not None:
        raise error


def _close_handles(handles: list[int]) -> None:
    error = None
    for handle in reversed(handles.copy()):
        if _api().CloseHandle(handle):
            handles.remove(handle)
        else:
            error = ctypes.WinError(ctypes.get_last_error())
    if error is not None:
        raise error


def _release_mapping(views: list[int], handles: list[int]) -> None:
    try:
        _close_handles(handles)
    finally:
        _unmap_views(views)


class WindowsSharedMapping:
    """Named backing sections mapped into one address range.

    ``buffer`` returns a fresh buffer-protocol object so consumers keep the
    allocation alive independently. Closing is refused while an export survives.
    No Python 3.12-only buffer protocol hooks are needed.
    """

    def __init__(
        self,
        segments: list[tuple[str, int, int]],
        creator_memory_check: Callable[[int], None] | None = None,
        *,
        private: bool = False,
    ) -> None:
        self._handles: list[int] = []
        self._views: list[int] = []
        self._array: ctypes.Array | None = None
        self._finalizer: weakref.finalize | None = None
        self._size = sum(length for _, _, length in segments)
        self.created = False
        placeholders = []
        api = _api()
        lock = (
            contextlib.nullcontext()
            if private
            else _creation_lock(segments[0][0])
        )
        with lock:
            try:
                if private:
                    self.created = True
                    if creator_memory_check is not None:
                        creator_memory_check(self._size)
                else:
                    first = api.OpenFileMappingW(6, False, segments[0][0])
                    if first:
                        self._handles.append(first)
                    elif ctypes.get_last_error() != 2:
                        raise ctypes.WinError(ctypes.get_last_error())
                    else:
                        self.created = True
                        if creator_memory_check is not None:
                            creator_memory_check(self._size)
                for index, (name, _, length) in enumerate(segments):
                    if not self.created and index == 0:
                        continue
                    if self.created:
                        handle = api.CreateFileMappingW(
                            ctypes.c_void_p(-1), None, 4,
                            length >> 32, length & 0xFFFFFFFF,
                            None if private else name,
                        )
                    else:
                        handle = api.OpenFileMappingW(6, False, name)
                    self._handles.append(_checked(handle))

                # Reserve once, then replace page-aligned pieces without an
                # unmap/reserve race or a 64-KiB restriction on segment boundaries.
                base = _checked(api.VirtualAlloc2(
                    None, None, self._size, 0x42000, 1, None, 0
                ))  # MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS
                placeholders.append((base, self._size))
                for handle, (_, offset, length) in zip(self._handles, segments):
                    address = base + offset
                    remaining = self._size - offset
                    if length < remaining:
                        _checked(api.VirtualFree(address, length, 0x8002))
                        placeholders.remove((address, remaining))
                        placeholders.extend([
                            (address, length), (address + length, remaining - length)
                        ])  # MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER splits it.
                    mapped = _checked(api.MapViewOfFile3(
                        handle, ctypes.c_void_p(-1), address, 0, length,
                        0x4000, 4, None, 0,
                    ))  # MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE
                    self._views.append(mapped)
                    if mapped != address:
                        raise OSError("Section was not mapped at its reserved address")
                    placeholders.remove((address, length))
                self._array = (ctypes.c_ubyte * self._size).from_address(base)
                self._finalizer = weakref.finalize(
                    self._array, _release_mapping, self._views, self._handles
                )
                # Let process teardown reclaim live exports rather than unmap
                # memory out from under native users during Python atexit.
                self._finalizer.atexit = False
            except BaseException:
                try:
                    _release_mapping(self._views, self._handles)
                except OSError:
                    logger.warning(
                        "Failed to release partial offload mapping", exc_info=True
                    )
                for address, _ in placeholders:
                    if not api.VirtualFree(address, 0, 0x8000):
                        logger.warning(
                            "Failed to release offload placeholder: %s",
                            ctypes.WinError(ctypes.get_last_error()),
                        )
                raise

    @property
    def buffer(self) -> memoryview:
        if self._array is None:
            raise ValueError("Mapping is closed")
        return memoryview(self._array).cast("B")

    @property
    def closed(self) -> bool:
        return not self._views

    def __len__(self) -> int:
        return len(self.buffer)

    def __getitem__(self, key):
        value = self.buffer[key]
        return bytes(value) if isinstance(key, slice) else value

    def __setitem__(self, key, value):
        self.buffer[key] = value

    def unlink(self) -> None:
        """Drop section handles; the last close removes names, not live views."""
        _close_handles(self._handles)

    def close(self) -> None:
        self.unlink()
        if self._array is not None:
            reference = weakref.ref(self._array)
            if self._finalizer is not None:
                self._finalizer.detach()
            self._array = None
            remaining = reference()
            if remaining is not None:
                self._array = remaining
                self._finalizer = weakref.finalize(
                    remaining, _release_mapping, self._views, self._handles
                )
                self._finalizer.atexit = False
                raise BufferError("Offload mapping still has exported buffers")
        _unmap_views(self._views)
