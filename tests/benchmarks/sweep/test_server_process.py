# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import signal
import socket
import sys

import pytest

from vllm.benchmarks.sweep.server import ServerProcess

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize("stop_kwargs", [{}, {"grace_period": 1.0}])
@pytest.mark.parametrize("parent_exits", [False, True])
def test_stop_cleans_up_server_process_group(parent_exits: bool, stop_kwargs):
    """Sweep cleanup must terminate workers even if the server already exited."""
    worker = """
import signal
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as connection:
    # A graceful stop should signal the parent and allow it to drain workers.
    signal.signal(signal.SIGTERM, lambda *_: connection.sendall(b"T"))
    connection.sendall(b"R")
    connection.recv(1)
"""
    script = """
import subprocess
import sys

worker = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
if sys.argv[3] == "True":
    sys.exit(1)
worker.wait()
"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        server = ServerProcess(
            [
                sys.executable,
                "-c",
                script,
                worker,
                str(listener.getsockname()[1]),
                str(parent_exits),
            ],
            [],
            show_stdout=True,
        )
        assert server.stop() is False
        try:
            with server:
                process = server._server_process
                connection, _ = listener.accept()
                with contextlib.closing(connection):
                    connection.settimeout(10)
                    assert connection.recv(1) == b"R"
                    if parent_exits:
                        assert process.wait(timeout=10) == 1
                    forced = server.stop(**stop_kwargs)
                    assert forced is ("grace_period" not in stop_kwargs)
                    assert server.stop() is False
                    # Windows may reset the socket instead of sending EOF.
                    with contextlib.suppress(ConnectionResetError):
                        assert connection.recv(1) == b"", "Server worker is still alive"
                    assert process.returncode is not None, "Server was not reaped"
        finally:
            # Keep failing regressions from leaking the deliberately orphaned worker.
            if server._server_process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    if sys.platform == "win32":
                        server._server_process.kill()
                    else:
                        os.killpg(server._server_process.pid, signal.SIGKILL)
                server._server_process.wait(timeout=10)
