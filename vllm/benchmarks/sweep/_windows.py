# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import _winapi
import ctypes
import subprocess
from contextlib import ExitStack
from ctypes import wintypes

import psutil

CREATE_SUSPENDED = 0x00000004
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateJobObjectW.restype = wintypes.HANDLE
_kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]


class ServerJob:
    """Keep workers in the server's job even if their parent exits first."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        with ExitStack() as rollback:
            rollback.callback(process.wait)
            rollback.callback(process.kill)
            self._job = _kernel32.CreateJobObjectW(None, None)
            if not self._job:
                raise ctypes.WinError(ctypes.get_last_error())
            rollback.callback(_winapi.CloseHandle, self._job)
            handle = _winapi.OpenProcess(
                _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, process.pid
            )
            try:
                if not _kernel32.AssignProcessToJobObject(self._job, handle):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _winapi.CloseHandle(handle)
            # The launcher must not spawn workers before it joins the job.
            psutil.Process(process.pid).resume()
            rollback.pop_all()

    def terminate(self) -> None:
        if self._job is None:
            return
        try:
            if not _kernel32.TerminateJobObject(self._job, 1):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _winapi.CloseHandle(self._job)
            self._job = None
