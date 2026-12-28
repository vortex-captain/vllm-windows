# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous views of named Windows sections, with exported-buffer ownership."""

import contextlib
import ctypes
import functools
import sys
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from ctypes import wintypes

from vllm.logger import init_logger

if sys.platform != "win32":
    raise ImportError("Windows section mappings require Windows")

logger = init_logger(__name__)

# Serialize process-local VirtualAlloc2/VirtualFree/MapViewOfFile3 calls so
# threads in one process do not thrash Windows' per-process VAD lock, while
# separate TP processes still map views concurrently without blocking each other.
_LOCAL_VIEW_MAP_LOCK = threading.Lock()
_MEM_EXTENDED_PARAMETER_NUMA_NODE = 2
_MEM_RESERVE_COMMIT_LARGE_PAGES = 0x20003000
_SE_PRIVILEGE_ENABLED = 0x2
_TOKEN_ADJUST_PRIVILEGES_QUERY = 0x28


class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _LuidAndAttributes(ctypes.Structure):
    _fields_ = [("Luid", _Luid), ("Attributes", wintypes.DWORD)]


class _TokenPrivileges(ctypes.Structure):
    _fields_ = [
        ("PrivilegeCount", wintypes.DWORD),
        ("Privileges", _LuidAndAttributes * 1),
    ]


class _MemExtendedParameter(ctypes.Structure):
    _fields_ = [
        ("type_and_reserved", ctypes.c_uint64),
        ("value", ctypes.c_uint64),
    ]


class _GroupAffinity(ctypes.Structure):
    _fields_ = [
        ("Mask", ctypes.c_size_t),
        ("Group", wintypes.WORD),
        ("Reserved", wintypes.WORD * 3),
    ]


class _ProcessorNumber(ctypes.Structure):
    _fields_ = [
        ("Group", wintypes.WORD),
        ("Number", ctypes.c_ubyte),
        ("Reserved", ctypes.c_ubyte),
    ]


@functools.cache
def _numa_api():
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    dll.GetNumaHighestNodeNumber.argtypes = [ctypes.POINTER(wintypes.ULONG)]
    dll.GetNumaHighestNodeNumber.restype = wintypes.BOOL
    dll.GetNumaNodeProcessorMaskEx.argtypes = [
        wintypes.USHORT,
        ctypes.POINTER(_GroupAffinity),
    ]
    dll.GetNumaNodeProcessorMaskEx.restype = wintypes.BOOL
    dll.GetCurrentProcessorNumberEx.argtypes = [ctypes.POINTER(_ProcessorNumber)]
    dll.GetCurrentProcessorNumberEx.restype = None
    dll.GetNumaProcessorNodeEx.argtypes = [
        ctypes.POINTER(_ProcessorNumber),
        ctypes.POINTER(wintypes.USHORT),
    ]
    dll.GetNumaProcessorNodeEx.restype = wintypes.BOOL
    return dll


def numa_node_has_cpus(node_id: int) -> bool:
    if node_id < 0 or node_id > 0xFFFF:
        return False
    affinity = _GroupAffinity()
    return bool(
        _numa_api().GetNumaNodeProcessorMaskEx(node_id, ctypes.byref(affinity))
        and affinity.Mask != 0
    )


@functools.cache
def _numa_highest_node() -> int:
    highest = wintypes.ULONG()
    if not _numa_api().GetNumaHighestNodeNumber(ctypes.byref(highest)):
        return 0
    return int(highest.value)


_cuda_attributes: dict[tuple[int, str], int] = {}


def cuda_device_attribute(device_index: int, name: str) -> int | None:
    """Read an optional CUDA driver attribute for a visible device ordinal."""
    key = (device_index, name)
    if key in _cuda_attributes:
        return _cuda_attributes[key]
    try:
        from cuda.bindings import driver
    except (ImportError, OSError):
        logger.debug("CUDA driver bindings unavailable", exc_info=True)
        return None
    attr = getattr(driver.CUdevice_attribute, name, None)
    if attr is None:
        logger.debug("CUDA bindings lack %s", name)
        return None
    (status,) = driver.cuInit(0)
    if status == driver.CUresult.CUDA_SUCCESS:
        status, device = driver.cuDeviceGet(device_index)
        if status == driver.CUresult.CUDA_SUCCESS:
            status, value = driver.cuDeviceGetAttribute(attr, device)
            if status == driver.CUresult.CUDA_SUCCESS:
                _cuda_attributes[key] = value
                return value
    logger.debug("Cannot query %s on GPU %d: %s", name, device_index, status)
    return None


def cuda_host_numa_node(device_index: int) -> int | None:
    # GPU memory nodes can be CPU-less; ask for the nearest host node.
    node = cuda_device_attribute(device_index, "CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID")
    return node if node is not None and numa_node_has_cpus(node) else None


def preferred_numa_node(device_index: int | None = None) -> int | None:
    """Return a preferred Windows NUMA node on multi-NUMA hosts, else None."""
    highest = _numa_highest_node()
    if highest == 0:
        return None
    if device_index is None:
        try:
            import torch

            if torch.cuda.is_available():
                device_index = torch.accelerator.current_device_index()
        except Exception:
            device_index = None
    if device_index is not None:
        try:
            from vllm.platforms import current_platform

            if hasattr(current_platform, "get_device_numa_node"):
                node = current_platform.get_device_numa_node(device_index)
                if node is not None and 0 <= node <= highest:
                    return node
        except Exception:
            logger.debug(
                "GPU NUMA query failed for device %s", device_index, exc_info=True
            )
    api = _numa_api()
    proc = _ProcessorNumber()
    api.GetCurrentProcessorNumberEx(ctypes.byref(proc))
    node_id = wintypes.USHORT()
    if (
        api.GetNumaProcessorNodeEx(ctypes.byref(proc), ctypes.byref(node_id))
        and 0 <= node_id.value <= highest
    ):
        return int(node_id.value)
    return None


@functools.cache
def _priv_api():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetLargePageMinimum.restype = ctypes.c_size_t

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.LookupPrivilegeValueW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.POINTER(_Luid),
    ]
    advapi32.LookupPrivilegeValueW.restype = wintypes.BOOL
    advapi32.AdjustTokenPrivileges.argtypes = [
        wintypes.HANDLE,
        wintypes.BOOL,
        ctypes.POINTER(_TokenPrivileges),
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.AdjustTokenPrivileges.restype = wintypes.BOOL
    return k32, advapi32


@functools.cache
def large_page_minimum() -> int:
    """Return Windows' large-page size in bytes (typically 2 MiB), or 0."""
    k32, _ = _priv_api()
    return int(k32.GetLargePageMinimum())


def enable_lock_memory_privilege() -> bool:
    """Enable SeLockMemoryPrivilege on the current process token if assigned."""
    k32, advapi32 = _priv_api()
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        k32.GetCurrentProcess(), _TOKEN_ADJUST_PRIVILEGES_QUERY, ctypes.byref(token)
    ):
        return False
    try:
        luid = _Luid()
        if not advapi32.LookupPrivilegeValueW(
            None, "SeLockMemoryPrivilege", ctypes.byref(luid)
        ):
            return False
        tp = _TokenPrivileges()
        tp.PrivilegeCount = 1
        tp.Privileges[0].Luid = luid
        tp.Privileges[0].Attributes = _SE_PRIVILEGE_ENABLED
        ctypes.set_last_error(0)
        ok = advapi32.AdjustTokenPrivileges(
            token, False, ctypes.byref(tp), 0, None, None
        )
        return bool(ok and ctypes.get_last_error() == 0)
    finally:
        k32.CloseHandle(token)


def _release_virtual_alloc(base: int) -> None:
    if not _api().VirtualFree(base, 0, 0x8000):  # MEM_RELEASE
        raise ctypes.WinError(ctypes.get_last_error())


def alloc_large_page_buffer(nbytes: int, numa_node: int | None = None) -> memoryview:
    """Allocate a private Windows large-page buffer backed by VirtualAlloc2."""
    if numa_node is not None and numa_node < 0:
        raise ValueError(f"Invalid NUMA node: {numa_node}")
    min_large = large_page_minimum()
    if min_large <= 0:
        raise OSError("Windows large pages are not supported on this host")
    if nbytes <= 0 or nbytes % min_large != 0:
        raise ValueError(
            f"Large-page size {nbytes} must be a positive multiple of {min_large}"
        )
    if not enable_lock_memory_privilege():
        raise PermissionError(
            "SeLockMemoryPrivilege is not granted to this user account. "
            "Ask an administrator to grant 'Lock pages in memory' "
            "(SeLockMemoryPrivilege) and sign out/in."
        )
    ext_param = (
        _MemExtendedParameter(_MEM_EXTENDED_PARAMETER_NUMA_NODE, numa_node)
        if numa_node is not None
        else None
    )
    ext_ptr = ctypes.byref(ext_param) if ext_param is not None else None
    ext_count = 1 if ext_param is not None else 0
    base = _checked(
        _api().VirtualAlloc2(
            None, None, nbytes, _MEM_RESERVE_COMMIT_LARGE_PAGES, 4, ext_ptr, ext_count
        )
    )
    arr = (ctypes.c_ubyte * nbytes).from_address(base)
    finalizer = weakref.finalize(arr, _release_virtual_alloc, base)
    finalizer.atexit = False  # type: ignore[misc]  # Writable property, not a slot.
    return memoryview(arr)


@functools.cache
def _api():
    dll = ctypes.WinDLL("kernelbase", use_last_error=True)
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    dword = wintypes.DWORD
    handle = wintypes.HANDLE
    signatures = {
        "CreateFileMappingW": (
            [handle, pointer, dword, dword, dword, wintypes.LPCWSTR],
            handle,
        ),
        "CreateFileMappingNumaW": (
            [handle, pointer, dword, dword, dword, wintypes.LPCWSTR, dword],
            handle,
        ),
        "OpenFileMappingW": ([dword, wintypes.BOOL, wintypes.LPCWSTR], handle),
        "MapViewOfFile3": (
            [
                handle,
                handle,
                pointer,
                ctypes.c_ulonglong,
                size,
                dword,
                dword,
                pointer,
                dword,
            ],
            pointer,
        ),
        "UnmapViewOfFile": ([pointer], wintypes.BOOL),
        "VirtualAlloc2": (
            [handle, pointer, size, dword, dword, pointer, dword],
            pointer,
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

    `buffer` returns a fresh buffer-protocol object so consumers keep the
    allocation alive independently. Closing is refused while an export survives.
    No Python 3.12-only buffer protocol hooks are needed.
    """

    def __init__(
        self,
        segments: Sequence[tuple[str | None, int, int]],
        creator_memory_check: Callable[[int], None] | None = None,
        *,
        private: bool = False,
        numa_node: int | None = None,
    ) -> None:
        if numa_node is not None and numa_node < 0:
            raise ValueError(f"Invalid NUMA node: {numa_node}")
        self._handles: list[int] = []
        self._views: list[int] = []
        self._array: ctypes.Array | None = None
        self._finalizer: weakref.finalize | None = None
        self._size = sum(length for _, _, length in segments)
        self.created = False
        self.numa_node = numa_node
        placeholders = []
        api = _api()
        first_name = segments[0][0]
        if private:
            lock: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
        else:
            if not first_name:
                raise ValueError("Shared mappings require a section name")
            lock = _creation_lock(first_name)
        # Hold the creation lock only while publishing/opening section handles;
        # process-local address reservation and view mapping run concurrently.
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
                        target_name = None if private else name
                        if numa_node is not None:
                            handle = api.CreateFileMappingNumaW(
                                ctypes.c_void_p(-1),
                                None,
                                4,
                                length >> 32,
                                length & 0xFFFFFFFF,
                                target_name,
                                numa_node,
                            )
                        else:
                            handle = api.CreateFileMappingW(
                                ctypes.c_void_p(-1),
                                None,
                                4,
                                length >> 32,
                                length & 0xFFFFFFFF,
                                target_name,
                            )
                    else:
                        handle = api.OpenFileMappingW(6, False, name)
                    self._handles.append(_checked(handle))
            except BaseException:
                try:
                    _close_handles(self._handles)
                except OSError:
                    logger.warning(
                        "Failed to release partial offload handles", exc_info=True
                    )
                raise

        ext_param = (
            _MemExtendedParameter(_MEM_EXTENDED_PARAMETER_NUMA_NODE, numa_node)
            if numa_node is not None
            else None
        )
        ext_ptr = ctypes.byref(ext_param) if ext_param is not None else None
        ext_count = 1 if ext_param is not None else 0
        try:
            with _LOCAL_VIEW_MAP_LOCK:
                # Reserve once, then replace page-aligned pieces without an
                # unmap/reserve race or a 64-KiB restriction on segment boundaries.
                base = _checked(
                    api.VirtualAlloc2(None, None, self._size, 0x42000, 1, None, 0)
                )  # MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS
                placeholders.append((base, self._size))
                for handle, (_, offset, length) in zip(self._handles, segments):
                    address = base + offset
                    remaining = self._size - offset
                    if length < remaining:
                        _checked(api.VirtualFree(address, length, 0x8002))
                        placeholders.remove((address, remaining))
                        placeholders.extend(
                            [(address, length), (address + length, remaining - length)]
                        )  # MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER splits it.
                    mapped = _checked(
                        api.MapViewOfFile3(
                            handle,
                            ctypes.c_void_p(-1),
                            address,
                            0,
                            length,
                            0x4000,
                            4,
                            ext_ptr,
                            ext_count,
                        )
                    )  # MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE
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
            self._finalizer.atexit = False  # type: ignore[misc]  # Writable property.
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
                self._finalizer.atexit = False  # type: ignore[misc]  # Writable property.
                raise BufferError("Offload mapping still has exported buffers")
        _unmap_views(self._views)
