# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from typing import Any

import torch
import torch.distributed

from .parallel_state import get_tp_group

if sys.platform == "win32":
    import math

    from .parallel_state import GroupCoordinator, get_windows_pynccl

    def all_reduce_inplace(
        tensor: torch.Tensor,
        group: GroupCoordinator,
        op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
        *,
        stream: torch.Stream | None = None,
    ) -> None:
        comm = get_windows_pynccl(group) if tensor.is_cuda else None
        if comm is None:
            torch.distributed.all_reduce(tensor, op=op, group=group.device_group)
            return
        buf = tensor.contiguous()
        comm.all_reduce(buf, out_tensor=buf, op=op, stream=stream)
        if buf is not tensor:
            tensor.copy_(buf)

    def all_gather_into_tensor(
        output: torch.Tensor, tensor: torch.Tensor, group: GroupCoordinator
    ) -> None:
        comm = get_windows_pynccl(group) if tensor.is_cuda else None
        if comm is None:
            torch.distributed.all_gather_into_tensor(
                output, tensor, group=group.device_group
            )
            return
        assert output.device == tensor.device and output.dtype == tensor.dtype
        assert (
            output.is_contiguous()
            and output.numel() == tensor.numel() * comm.world_size
        )
        comm.all_gather(
            output.unsqueeze(-1).view(torch.uint8),
            tensor.contiguous().unsqueeze(-1).view(torch.uint8),
        )

    def all_gather_list(
        tensor: torch.Tensor, group: GroupCoordinator
    ) -> list[torch.Tensor]:
        if tensor.is_cuda and get_windows_pynccl(group) is not None:
            output = tensor.new_empty((group.world_size, *tensor.shape))
            all_gather_into_tensor(output, tensor, group)
            return list(output.unbind())
        result = [torch.zeros_like(tensor) for _ in range(group.world_size)]
        torch.distributed.all_gather(result, tensor, group=group.device_group)
        return result

    def all_to_all_into(
        output: torch.Tensor,
        tensor: torch.Tensor,
        group: GroupCoordinator,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
        *,
        async_op: bool = False,
    ) -> None:
        comm = get_windows_pynccl(group) if tensor.is_cuda else None
        if comm is None:
            work = torch.distributed.all_to_all_single(
                output,
                tensor,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group.device_group,
                async_op=async_op,
            )
            if async_op:
                work.wait()
            return

        # Input and output rows can have different shapes (e.g. ShardQ).
        # Convert each side's splits independently to element counts.
        def counts(buf: torch.Tensor, splits: list[int] | None) -> list[int]:
            if not splits:
                assert buf.shape[0] % comm.world_size == 0
                return [buf.numel() // comm.world_size] * comm.world_size
            assert len(splits) == comm.world_size and sum(splits) == buf.shape[0]
            assert all(n >= 0 for n in splits)
            width = math.prod(buf.shape[1:])
            return [n * width for n in splits]

        assert output.device == tensor.device and output.dtype == tensor.dtype
        comm.all_to_all_single(
            output.view(-1),
            tensor.view(-1),
            counts(output, output_split_sizes),
            counts(tensor, input_split_sizes),
        )


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    return get_tp_group().all_reduce(input_)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_tp_group().all_gather(input_, dim)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Reduce-Scatter the input tensor across model parallel group."""
    return get_tp_group().reduce_scatter(input_, dim)


def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    return get_tp_group().gather(input_, dst, dim)


def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)
