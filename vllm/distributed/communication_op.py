# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from typing import Any

import torch
import torch.distributed

from .parallel_state import get_tp_group

if sys.platform == "win32":
    from torch.distributed import ProcessGroup

    from .parallel_state import GroupCoordinator, get_windows_pynccl

    def _device_group(group: GroupCoordinator | ProcessGroup) -> ProcessGroup:
        return group if isinstance(group, ProcessGroup) else group.device_group

    def all_reduce_inplace(
        tensor: torch.Tensor,
        group: GroupCoordinator | ProcessGroup,
        op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
        *,
        stream: torch.Stream | None = None,
    ) -> None:
        comm = get_windows_pynccl(group) if tensor.is_cuda else None
        if comm is None:
            torch.distributed.all_reduce(tensor, op=op, group=_device_group(group))
            return
        buf = tensor.contiguous()
        comm.all_reduce(buf, out_tensor=buf, op=op, stream=stream)
        if buf is not tensor:
            tensor.copy_(buf)

    def all_gather_into_tensor(
        output: torch.Tensor,
        tensor: torch.Tensor,
        group: GroupCoordinator | ProcessGroup,
    ) -> None:
        comm = get_windows_pynccl(group) if tensor.is_cuda else None
        if comm is None:
            torch.distributed.all_gather_into_tensor(
                output, tensor, group=_device_group(group)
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
        group: GroupCoordinator | ProcessGroup,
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
                group=_device_group(group),
                async_op=async_op,
            )
            if async_op:
                work.wait()
            return

        comm.all_to_all_single(
            output, tensor, output_split_sizes or [], input_split_sizes or []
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
