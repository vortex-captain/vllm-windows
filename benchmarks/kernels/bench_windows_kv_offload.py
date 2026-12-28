# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark Windows CPU KV offloading.

Runs host-memory benchmarks (mapping, prefaulting, 4 KiB vs 2 MiB large pages,
handle-leak check, cudart lookup) on any Windows host, plus GPU pinning and
DMA transfer checks when an NVIDIA CUDA GPU is available.

Run: python benchmarks/kernels/bench_windows_kv_offload.py
Transfer rates are GiB/s.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import gc
import json
import os
import statistics
import sys
import threading
import time
import uuid

import psutil
import torch

import vllm.v1.kv_offload.cpu.shared_offload_region as sor
from vllm.utils.system_utils import find_loaded_libraries
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

if sys.platform == "win32":
    from vllm.v1.kv_offload.cpu.windows_mmap import (
        enable_lock_memory_privilege,
        large_page_minimum,
        preferred_numa_node,
    )


def wait_cpu_idle(threshold: float = 20.0, max_wait: float = 30.0) -> float:
    t0 = time.monotonic()
    psutil.cpu_percent(interval=0.2)
    while True:
        usage = psutil.cpu_percent(interval=0.4)
        if usage < threshold or (time.monotonic() - t0) >= max_wait:
            return usage


def check_cudart_lookup() -> dict[str, object]:
    saved = {
        k: os.environ.pop(k, None)
        for k in ("VLLM_CUDART_SO_PATH", "CUDA_HOME", "CUDA_ROOT", "CUDA_PATH")
    }
    try:
        libs = find_loaded_libraries("libcudart")
        if not libs:
            return {"skipped": "CUDA runtime not found"}
        dll = ctypes.CDLL(libs[0])
        return {"resolved": os.path.basename(libs[0]), "loaded": bool(dll._handle)}
    except (ValueError, OSError) as exc:
        return {"skipped": str(exc)}
    finally:
        os.environ.pop("VLLM_CUDART_SO_PATH", None)
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def bench_shared_map(
    workers: int = 8, num_segments: int = 32, total_mb: int = 64, runs: int = 7
) -> list[float]:
    times: list[float] = []
    chunk_bytes = (total_mb << 20) // 32

    def worker(rank: int, eid: str, barrier: threading.Barrier) -> SharedOffloadRegion:
        return SharedOffloadRegion(
            engine_id=eid,
            num_chunks=32,
            rank=rank,
            kv_bytes_per_chunk=chunk_bytes,
            cpu_page_size=chunk_bytes // workers,
            num_segments=num_segments,
            populate=False,
            barrier=barrier.wait,
        )

    for _ in range(runs):
        eid = f"bench-{uuid.uuid4()}"
        barrier = threading.Barrier(workers, timeout=30)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(worker, i, eid, barrier) for i in range(workers)]
            regions = [f.result() for f in futures]
        times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        for r in regions:
            r.cleanup()
    return times


def bench_private_prefault(
    total_mb: int = 128, num_chunks: int = 512, runs: int = 5
) -> list[float]:
    times: list[float] = []
    chunk_bytes = (total_mb << 20) // num_chunks
    for _ in range(runs):
        t0 = time.perf_counter()
        r = SharedOffloadRegion(
            engine_id=f"bench-priv-{uuid.uuid4()}",
            num_chunks=num_chunks,
            rank=0,
            kv_bytes_per_chunk=chunk_bytes,
            cpu_page_size=chunk_bytes,
            private=True,
            populate=True,
        )
        times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        r.cleanup()
    return times


def bench_whole_prefault(
    total_mb: int = 256, num_segments: int = 32, runs: int = 5
) -> list[float]:
    times: list[float] = []
    chunk_bytes = (total_mb << 20) // 32
    for _ in range(runs):
        t0 = time.perf_counter()
        r = SharedOffloadRegion(
            engine_id=f"bench-whole-{uuid.uuid4()}",
            num_chunks=32,
            rank=0,
            kv_bytes_per_chunk=chunk_bytes,
            cpu_page_size=chunk_bytes,
            num_segments=num_segments,
            populate=True,
        )
        times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        r.cleanup()
    return times


def bench_host_buffer(
    size_mb: int, hugepage_size: int | None, runs: int = 5
) -> dict[str, object]:
    nbytes = size_mb << 20
    # Warmup
    b = alloc_host_buffer(nbytes, hugepage_size)
    del b
    gc.collect()

    alloc_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        buf = alloc_host_buffer(nbytes, hugepage_size)
        alloc_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
        del buf
        gc.collect()

    buf = alloc_host_buffer(nbytes, hugepage_size)
    arr = buf.numpy()
    seq_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        arr.fill(1)
        seq_ms.append((time.perf_counter() - t0) * 1000.0)
    stride_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        arr[::4096] += 1
        stride_ms.append((time.perf_counter() - t0) * 1000.0)
    del arr, buf
    gc.collect()

    return {
        "alloc_med_ms": round(statistics.median(alloc_ms), 2),
        "alloc_runs_ms": alloc_ms,
        "seq_fill_med_ms": round(statistics.median(seq_ms), 3),
        "stride4k_med_ms": round(statistics.median(stride_ms), 3),
    }


def check_handle_stress(cycles: int = 100) -> dict[str, int]:
    proc = psutil.Process()
    gc.collect()
    h0 = proc.num_handles()
    for _ in range(cycles):
        eid = f"stress-{uuid.uuid4()}"
        r1 = SharedOffloadRegion(
            engine_id=eid,
            num_chunks=6,
            rank=0,
            kv_bytes_per_chunk=4096,
            cpu_page_size=4096,
            num_segments=3,
            numa_node=0,
        )
        r2 = SharedOffloadRegion(
            engine_id=eid,
            num_chunks=6,
            rank=0,
            kv_bytes_per_chunk=4096,
            cpu_page_size=4096,
            num_segments=3,
            numa_node=0,
        )
        rp = SharedOffloadRegion(
            engine_id=f"{eid}-p",
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=4096,
            cpu_page_size=4096,
            private=True,
            numa_node=0,
        )
        hb = alloc_host_buffer(8192, numa_node=0)
        del hb
        rp.cleanup()
        r2.cleanup()
        r1.cleanup()
    gc.collect()
    h1 = proc.num_handles()
    return {"before": h0, "after": h1, "delta": h1 - h0}


def check_gpu_pinning_and_transfer(
    has_large_pages: bool, size_mb: int = 64
) -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA device"}

    from vllm.v1.kv_offload.cpu.gpu_worker import pin_mmap_region
    from vllm.v1.kv_offload.cpu.host_register import host_register, host_unregister

    torch.accelerator.set_device_index(0)
    out: dict[str, object] = {"device_name": torch.cuda.get_device_name(0)}

    # 1) Multi-segment SharedOffloadRegion pin_mmap_region (whole-region)
    chunk_bytes = (size_mb << 20) // 16
    r = SharedOffloadRegion(
        engine_id=f"gpu-pin-{uuid.uuid4()}",
        num_chunks=16,
        rank=0,
        kv_bytes_per_chunk=chunk_bytes,
        cpu_page_size=chunk_bytes,
        num_segments=4,
        populate=True,
    )
    try:
        t0 = time.perf_counter()
        pin_mmap_region(r, max_chunk_bytes=chunk_bytes * 6)
        out["segmented_whole_pin_ok"] = r.is_pinned
        out["segmented_whole_pin_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        out["segmented_whole_pin_calls"] = len(r.pinned_addresses)

        # Verify async H2D & D2H across the pinned multi-segment buffer
        assert r.is_pinned and r.pinned_addresses[0] == r.base_tensor.data_ptr()
        src = r.base_tensor
        # A view may itself have multiple registrations. DMA cannot cross one.
        starts = [ptr - src.data_ptr() for ptr in r.pinned_addresses]
        spans = list(zip(starts, starts[1:] + [src.nbytes]))
        src.fill_(42)
        gpu = torch.empty_like(src, device="cuda")
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        for start, end in spans:
            gpu[start:end].copy_(src[start:end], non_blocking=True)
        torch.accelerator.synchronize()
        h2d_ms = (time.perf_counter() - t0) * 1000.0

        src.zero_()
        t0 = time.perf_counter()
        for start, end in spans:
            src[start:end].copy_(gpu[start:end], non_blocking=True)
        torch.accelerator.synchronize()
        d2h_ms = (time.perf_counter() - t0) * 1000.0

        out["segmented_h2d_gbps"] = round((size_mb / 1024.0) / (h2d_ms / 1000.0), 2)
        out["segmented_d2h_gbps"] = round((size_mb / 1024.0) / (d2h_ms / 1000.0), 2)
        out["segmented_data_match"] = bool((src == 42).all().item())
        del gpu
    finally:
        src = None
        r.cleanup()

    # 2) Multi-segment worker_slot_only pinning
    r_slot = SharedOffloadRegion(
        engine_id=f"gpu-slot-{uuid.uuid4()}",
        num_chunks=1,
        rank=0,
        kv_bytes_per_chunk=5 * (2 << 20),
        cpu_page_size=3 * (2 << 20),
        num_segments=3,
        populate=True,
    )
    try:
        pin_mmap_region(r_slot, worker_slot_only=True)
        out["segmented_slot_pin_ok"] = r_slot.is_pinned
        out["segmented_slot_pin_calls"] = len(r_slot.pinned_addresses)
    finally:
        r_slot.cleanup()

    # 3) 4 KiB vs 2 MiB host_buffer cudaHostRegister + DMA bandwidth
    for label, hp in [("4KiB", None), ("2MiB", large_page_minimum())]:
        if hp is not None and not has_large_pages:
            out[f"host_buffer_{label}_pin"] = (
                "skipped (SeLockMemoryPrivilege not granted)"
            )
            continue
        buf = alloc_host_buffer(size_mb << 20, hp)
        buf.fill_(17)
        ptr = buf.data_ptr()
        t0 = time.perf_counter()
        ok = host_register(ptr, buf.nbytes)
        reg_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        entry: dict[str, object] = {"host_register_ok": ok, "register_ms": reg_ms}
        try:
            gpu = torch.empty(buf.shape, dtype=buf.dtype, device="cuda")
            torch.accelerator.synchronize()
            t0 = time.perf_counter()
            gpu.copy_(buf, non_blocking=True)
            torch.accelerator.synchronize()
            h2d_ms = (time.perf_counter() - t0) * 1000.0
            entry["h2d_gbps"] = round((size_mb / 1024.0) / (h2d_ms / 1000.0), 2)
            entry["data_match"] = bool((gpu == 17).all().item())
            del gpu
        finally:
            if ok:
                host_unregister(ptr)
            del buf
            gc.collect()
        out[f"host_buffer_{label}_pin"] = entry

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    if sys.platform != "win32":
        parser.error("This benchmark requires Windows")
    parser.add_argument("--size-mb", type=int, default=256)
    parser.add_argument("--gpu-size-mb", type=int, default=64)
    parser.add_argument("--skip-idle-gate", action="store_true")
    args = parser.parse_args()
    if args.size_mb <= 0 or args.size_mb % 2 or args.gpu_size_mb <= 0:
        parser.error("Use a positive even host size and a positive GPU size in MiB")

    sor._MIN_SEGMENT_BYTES = 4096
    cpu_pct = 0.0 if args.skip_idle_gate else wait_cpu_idle()
    has_lp = enable_lock_memory_privilege()

    # Warmup
    bench_shared_map(runs=2)
    t_shared = bench_shared_map(runs=7)
    t_priv = bench_private_prefault(total_mb=128, num_chunks=512, runs=5)
    t_whole = bench_whole_prefault(total_mb=args.size_mb, num_segments=32, runs=5)

    results: dict[str, object] = {
        "cpu_count": os.cpu_count(),
        "cpu_idle_pct": cpu_pct,
        "preferred_numa_node": preferred_numa_node(),
        "large_page_minimum_bytes": large_page_minimum(),
        "se_lock_memory_privilege": has_lp,
        "cudart_lookup": check_cudart_lookup(),
        "shared_8w_32seg_64MiB_map_med_ms": round(statistics.median(t_shared), 2),
        "private_128MiB_512chunks_prefault_med_ms": round(statistics.median(t_priv), 2),
        "whole_32seg_prefault_med_ms": round(statistics.median(t_whole), 2),
        "host_buffer_4KiB": bench_host_buffer(args.size_mb, None, runs=5),
        "host_buffer_2MiB": (
            bench_host_buffer(args.size_mb, large_page_minimum(), runs=5)
            if has_lp
            else "skipped (SeLockMemoryPrivilege not granted)"
        ),
        "handle_stress_100": check_handle_stress(100),
        "gpu_checks": check_gpu_pinning_and_transfer(has_lp, size_mb=args.gpu_size_mb),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
