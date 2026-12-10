# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vllm.compilation.compiler_interface import (
    CompilerInterface,
    InductorStandaloneAdaptor,
)
from vllm.env_override import _patch_windows_inductor_build_paths


@pytest.mark.skipif(sys.platform != "win32", reason="Windows directory junctions")
def test_windows_inductor_patch_is_idempotent():
    from torch._inductor import cpp_builder

    _patch_windows_inductor_build_paths()
    run = cpp_builder.run_compile_cmd
    _patch_windows_inductor_build_paths()
    assert cpp_builder.run_compile_cmd is run


@pytest.mark.skipif(sys.platform != "win32", reason="Windows directory junctions")
@pytest.mark.parametrize(("subdir", "min_units"), [("cache", 248), ("./cache//i", 280)])
def test_windows_inductor_build_paths(tmp_path, monkeypatch, subdir, min_units):
    from torch._inductor import cpp_builder

    cache = f"{tmp_path.as_posix()}/{subdir}"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", cache.replace("/", "\\"))
    source = Path(cache) / "source"
    obj = source.parent / "k_CxxBuild" / "k.obj"
    padding = "d" * (min_units - len(str(obj).encode("utf-16-le")) // 2 - 1)
    cwd = source.parent / padding / obj.parent.name
    cwd.mkdir(parents=True)
    source.write_bytes(b"kernel")

    # Run a compiler stand-in through Inductor. Both spellings must resolve
    # through the junction, and relative outputs must land in the real cwd.
    probe = (
        "import sys; from pathlib import Path; paths = list(map(Path, sys.argv[1:])); "
        "assert all(not p.is_absolute() for p in paths); "
        "Path('out').write_bytes(b''.join(p.read_bytes() for p in paths))"
    )
    cpp_builder.run_compile_cmd(
        f'"{Path(sys.executable).as_posix()}" -c "{probe}" '
        f'"{cache}/source" "{source.as_posix()}"',
        cwd=f"{cache}/{cwd.relative_to(source.parent).as_posix()}",
    )
    assert (cwd / "out").read_bytes() == b"kernelkernel"


@pytest.mark.parametrize("save_format", ["binary", "unpacked"])
def test_inductor_standalone_load_uses_current_cache_dir(
    tmp_path: Path,
    save_format: str,
):
    old_cache_dir = tmp_path / "old"
    new_cache_dir = tmp_path / "new"
    key = "artifact_shape_None_subgraph_0"

    adaptor = InductorStandaloneAdaptor(use_aot_compile=True, save_format=save_format)
    adaptor.initialize_cache(str(new_cache_dir))

    # Simulate a handle persisted before the cache directory was relocated.
    handle = (key, str(old_cache_dir / key))

    with (
        patch(
            "torch._inductor.CompiledArtifact.load",
            return_value=MagicMock(),
        ) as load_mock,
        patch(
            "torch._inductor.compile_fx.graph_returns_tuple",
            return_value=True,
        ),
    ):
        adaptor.load(
            handle=handle,
            graph=MagicMock(),
            example_inputs=[],
            graph_index=0,
            compile_range=MagicMock(),
        )

    load_mock.assert_called_once_with(
        path=str(new_cache_dir / key),
        format=save_format,
    )


@pytest.mark.parametrize("raises", [False, True])
def test_opt_out_functorch_config_is_scoped(monkeypatch, raises):
    from contextlib import nullcontext

    import torch

    from vllm.compilation.compiler_interface import (
        get_inductor_factors,
        set_functorch_config,
    )

    config = torch._functorch.config
    monkeypatch.setenv("VLLM_USE_MEGA_AOT_ARTIFACT", "1")
    from vllm.envs import disable_envs_cache

    disable_envs_cache()
    with config.patch(bundled_autograd_cache=True):
        error = pytest.raises(RuntimeError, match="probe") if raises else nullcontext()
        with error, set_functorch_config(use_aot_compile=False):
            assert config.bundled_autograd_cache is False
            if raises:
                raise RuntimeError("probe")
        assert config.bundled_autograd_cache is True
        original = type(config).save_config_portable
        observed = []

        def observe(module):
            if module is config:
                observed.append(config.bundled_autograd_cache)
            return original(module)

        with patch.object(type(config), "save_config_portable", new=observe):
            get_inductor_factors(use_aot_compile=False)
        assert observed == [False]
        assert config.bundled_autograd_cache is True


def test_opt_out_ignores_existing_direct_cache_index(tmp_path, monkeypatch):
    import builtins

    from vllm.compilation.backends import CompilerManager
    from vllm.config import CompilationConfig, CompilationMode
    from vllm.config.utils import Range
    from vllm.envs import disable_envs_cache

    monkeypatch.setenv("VLLM_USE_STANDALONE_COMPILE", "1")
    disable_envs_cache()
    cache = tmp_path / "rank_0_0" / "decoder"
    cache.mkdir(parents=True)
    index = cache / "vllm_compile_cache.py"
    index.write_text("old index must not be read")
    manager = CompilerManager(
        CompilationConfig(mode=CompilationMode.VLLM_COMPILE), use_aot_compile=False
    )
    real_open = builtins.open
    reads = []

    def check_open(path, *args, **kwargs):
        if str(path) == str(index):
            reads.append(path)
            raise AssertionError("read old index")
        return real_open(path, *args, **kwargs)

    with (
        patch.object(manager.compiler, "initialize_cache"),
        patch("builtins.open", side_effect=check_open),
    ):
        manager.initialize_cache(str(cache), prefix="decoder")
    assert Path(manager.cache_file_path) == index
    assert reads == []
    compile_range = Range(1, 8)
    manager.cache[(compile_range, 0, manager.compiler.name)] = {
        "graph_handle": ("old", "unused"),
        "cache_key": "old",
    }
    with patch.object(
        manager.compiler, "load", side_effect=AssertionError("direct load")
    ) as load:
        assert manager.load(MagicMock(), [], 0, compile_range) is None
        load.assert_not_called()
    assert index.read_text() == "old index must not be read"


def test_subclass_with_compute_hash_fails_loudly():
    """A stale override would otherwise drop out of the compile cache key."""
    with pytest.raises(TypeError, match="compile_factors"):

        class StaleCompiler(CompilerInterface):
            def compute_hash(self, vllm_config) -> str:
                return "stale"
