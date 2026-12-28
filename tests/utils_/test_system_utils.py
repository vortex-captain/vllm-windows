# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import psutil
import pytest

from vllm.utils import system_utils
from vllm.utils.system_utils import (
    _maybe_force_spawn,
    suppress_stdout,
    unique_filepath,
)


def test_unique_filepath():
    temp_dir = tempfile.mkdtemp()
    path_fn = lambda i: Path(temp_dir) / f"file_{i}.txt"
    paths = set()
    for _ in range(10):
        path = unique_filepath(path_fn)
        path.write_text("test")
        paths.add(path)
    assert len(paths) == 10
    assert len(list(Path(temp_dir).glob("*.txt"))) == 10


@pytest.mark.parametrize("start_method", [None, "fork"])
@pytest.mark.parametrize(
    "numa_args, force_spawn",
    [
        (["--numa-bind"], True),
        (["--numa-bind-nodes", "0"], True),
        (["--numa-bind-nodes=0"], True),
        (["--numa-bind-cpus", "0-3"], True),
        (["--numa-bind-cpus=0-3"], True),
        (["--numa_bind"], True),
        (["--numa_bind_nodes", "0"], True),
        (["--numa_bind_cpus=0-3"], True),
        ([], False),
        (["--no-numa-bind"], False),
    ],
)
def test_numa_bind_cli_start_method(monkeypatch, start_method, numa_args, force_spawn):
    if start_method is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", start_method)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", *numa_args])
    for check in (
        "is_in_ray_actor",
        "cuda_is_initialized",
        "cuda_is_in_bad_fork",
        "xpu_is_initialized",
        "in_wsl",
    ):
        monkeypatch.setattr(system_utils, check, lambda: False)

    _maybe_force_spawn()
    expected_method = "spawn" if force_spawn else start_method
    assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == expected_method


def test_suppress_stdout_when_sys_stdout_has_no_fd(capfd):
    with contextlib.redirect_stdout(io.StringIO()), suppress_stdout():
        os.write(1, b"c library output\n")
    assert "c library output" not in capfd.readouterr().out


def test_suppress_stdout_keeps_stderr_when_sys_stdout_is_stderr(capfd, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stderr)
    with suppress_stdout():
        os.write(1, b"c library output\n")
        os.write(sys.stderr.fileno(), b"error message\n")
    out, err = capfd.readouterr()
    assert "c library output" not in out
    assert "error message" in err


def test_kill_process_tree_skips_child_that_exits_mid_walk(monkeypatch):
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    target, *children = procs = [subprocess.Popen(sleep) for _ in range(4)]
    try:
        # List the children while they are alive, then let one exit and be
        # reaped before the walk reaches it, so psutil's name() raises.
        listed = [psutil.Process(p.pid) for p in children]
        children[1].terminate()
        children[1].wait(timeout=10)
        monkeypatch.setattr(
            psutil.Process, "children", lambda self, recursive=False: listed
        )

        system_utils.kill_process_tree(target.pid)

        # The exited child died from our SIGTERM; the rest were SIGKILLed.
        assert children[1].returncode == (
            1 if sys.platform == "win32" else -signal.SIGTERM
        )
        for p in (children[0], children[2], target):
            assert p.wait(timeout=10) == (
                signal.SIGTERM if sys.platform == "win32" else -signal.SIGKILL
            )
    finally:
        for p in procs:
            p.kill()
            p.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="Requires Unix fork")
def test_forked_child_can_use_openmp_after_parent_did():
    """A forked child deadlocks in libgomp if its parent already ran a parallel
    region, unless get_mp_context() releases the parent's OpenMP workers."""
    script = """
import torch
from vllm.utils.system_utils import get_mp_context

torch.set_num_threads(4)
x = torch.randn(1024, 1024)
torch.einsum("in,jn->ij", x, x)
proc = get_mp_context().Process(target=torch.zeros, args=(64 * 1024 * 1024,))
proc.start()
proc.join(60)
hung = proc.is_alive()
proc.kill()
raise SystemExit(1 if hung else proc.exitcode)
"""
    env = os.environ | {"VLLM_WORKER_MULTIPROC_METHOD": "fork"}
    result = subprocess.run([sys.executable, "-c", script], env=env, timeout=120)
    assert result.returncode == 0


def test_kill_process_tree_uses_psutil_kill_on_windows(monkeypatch):
    killed: list[int] = []

    class FakeProcess:
        def __init__(self, pid: int, children: list["FakeProcess"] | None = None):
            self.pid = pid
            self._children = children or []

        def children(self, recursive: bool):
            assert recursive
            return self._children

        def kill(self):
            killed.append(self.pid)

    child_one = FakeProcess(11)
    child_two = FakeProcess(12)
    parent = FakeProcess(10, [child_one, child_two])

    monkeypatch.setattr(system_utils.sys, "platform", "win32")
    monkeypatch.setattr(system_utils.psutil, "Process", lambda pid: parent)

    system_utils.kill_process_tree(10)

    assert killed == [11, 12, 10]


def test_kill_process_tree_surfaces_access_denied_after_remaining_kills(monkeypatch):
    attempted: list[int] = []
    access_denied = system_utils.psutil.AccessDenied(pid=11)

    class FakeProcess:
        def __init__(
            self,
            pid: int,
            error: Exception | None = None,
            children: list["FakeProcess"] | None = None,
        ):
            self.pid = pid
            self._error = error
            self._children = children or []

        def children(self, recursive: bool):
            assert recursive
            return self._children

        def kill(self):
            attempted.append(self.pid)
            if self._error is not None:
                raise self._error

    child_denied = FakeProcess(11, access_denied)
    child_exited = FakeProcess(12, system_utils.psutil.NoSuchProcess(pid=12))
    parent = FakeProcess(10, children=[child_denied, child_exited])

    monkeypatch.setattr(system_utils.sys, "platform", "win32")
    monkeypatch.setattr(system_utils.psutil, "Process", lambda pid: parent)

    with pytest.raises(system_utils.psutil.AccessDenied) as exc_info:
        system_utils.kill_process_tree(10)

    assert exc_info.value is access_denied
    assert attempted == [11, 12, 10]


def test_find_loaded_libraries_windows_cudart_lookup(tmp_path, monkeypatch):
    """Windows cudart lookup uses dirname(nvcc), checks <arch> subdir, falls
    back to torch/lib, and never caches a nonexistent path."""
    import torch

    cuda_major = torch.version.cuda.split(".")[0] if torch.version.cuda else "12"
    if cuda_major < "12":
        cuda_major += "0"
    dll_name = f"cudart64_{cuda_major}.dll"
    arch = (
        "arm64"
        if system_utils.platform.machine().lower() in ("arm64", "aarch64")
        else "x64"
    )

    monkeypatch.setattr(system_utils.platform, "system", lambda: "Windows")
    # Register VLLM_CUDART_SO_PATH with monkeypatch before deleting so teardown
    # restores its original state even when initially unset.
    monkeypatch.setenv("VLLM_CUDART_SO_PATH", "")
    for var in ("VLLM_CUDART_SO_PATH", "CUDA_HOME", "CUDA_ROOT", "CUDA_PATH"):
        monkeypatch.delenv(var, raising=False)

    # 1) CUDA_* unset -> resolve via dirname(nvcc)/<arch>/cudart64_<major>.dll
    nvcc_bin = tmp_path / "cuda" / "bin"
    nvcc_exe = nvcc_bin / "nvcc.exe"
    arch_dll = nvcc_bin / arch / dll_name
    arch_dll.parent.mkdir(parents=True)
    nvcc_exe.write_bytes(b"")
    arch_dll.write_bytes(b"")
    monkeypatch.setattr(system_utils, "which", lambda name: str(nvcc_exe))

    found = system_utils.find_loaded_libraries("libcudart")
    assert found == [os.path.abspath(str(arch_dll))]
    assert os.environ["VLLM_CUDART_SO_PATH"] == found[0]

    # 2) Neither CUDA_* nor nvcc has DLL -> fall back to torch/lib
    os.environ.pop("VLLM_CUDART_SO_PATH")
    arch_dll.unlink()
    fake_torch_dir = tmp_path / "fake_torch"
    torch_dll = fake_torch_dir / "lib" / dll_name
    torch_dll.parent.mkdir(parents=True)
    torch_dll.write_bytes(b"")
    monkeypatch.setattr(torch, "__file__", str(fake_torch_dir / "__init__.py"))

    found = system_utils.find_loaded_libraries("libcudart")
    assert found == [os.path.abspath(str(torch_dll))]

    # 3) Missing everywhere -> raises ValueError and does not poison env var
    os.environ.pop("VLLM_CUDART_SO_PATH")
    torch_dll.unlink()
    with pytest.raises(ValueError, match="VLLM_CUDART_SO_PATH is not set"):
        system_utils.find_loaded_libraries("libcudart")
    assert "VLLM_CUDART_SO_PATH" not in os.environ

