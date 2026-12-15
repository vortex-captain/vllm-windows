# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


# ===================== import region =====================
import contextlib
import sys
import threading

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_UNIQUE_ID_BYTES,
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
    ncclRedOpTypeEnum,
    ncclUniqueId,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

_warmup_tls = threading.local()


def _warmup_deferred() -> bool:
    return getattr(_warmup_tls, "deferred", False)


@contextlib.contextmanager
def defer_comm_warmup_on_rocm():
    """Build communicators on this thread without their warm-up on ROCm, where
    the warm-up can deadlock if built next to a live engine whose existing
    communicators still have collectives in flight; instead the warm-up is
    deferred to when the engine is quiet (during commit).
    """
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        yield
        return
    prev = _warmup_deferred()
    _warmup_tls.deferred = True
    try:
        yield
    finally:
        _warmup_tls.deferred = prev


_NCCL_SYMM_OPS_REGISTERED = False

_NCCL_SUSPEND_MEM = 0x01


def register_nccl_symmetric_ops(pynccl_comm):
    from vllm.distributed.device_communicators.pynccl_allocator import (
        nccl_symm_mem_context,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    global _NCCL_SYMM_OPS_REGISTERED
    if _NCCL_SYMM_OPS_REGISTERED:
        return
    _NCCL_SYMM_OPS_REGISTERED = True

    def all_reduce_symmetric_with_copy_impl(input_tensor: torch.Tensor) -> torch.Tensor:
        with nccl_symm_mem_context(pynccl_comm):
            symm_input = torch.empty_like(input_tensor)
            symm_output = torch.empty_like(input_tensor)
        symm_input.copy_(input_tensor)
        symm_output = pynccl_comm.all_reduce(symm_input, symm_output)
        return symm_output

    def all_reduce_symmetric_with_copy_fake(input_tensor: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(input_tensor)

    direct_register_custom_op(
        op_name="all_reduce_symmetric_with_copy",
        op_func=all_reduce_symmetric_with_copy_impl,
        fake_impl=all_reduce_symmetric_with_copy_fake,
    )


if sys.platform == "win32":
    import time
    from datetime import timedelta

    def _validate_splits(sizes: list[int], world_size: int, rows: int) -> None:
        if (
            len(sizes) != world_size
            or any(not isinstance(n, int) or n < 0 for n in sizes)
            or sum(sizes) != rows
        ):
            raise ValueError(
                f"Expected {world_size} non-negative integer splits totaling "
                f"{rows} rows, got {sizes}"
            )

    def _reduction_op(dtype: torch.dtype, op: ReduceOp) -> ReduceOp:
        if dtype == torch.bool:
            if op == ReduceOp.SUM:
                return ReduceOp.MAX
            if op == ReduceOp.AVG:
                raise ValueError("Cannot use ReduceOp.AVG with boolean inputs")
        elif (
            ncclDataTypeEnum.from_torch(dtype) == ncclDataTypeEnum.ncclUint8
            and dtype != torch.uint8
        ):
            raise ValueError(f"Cannot reduce byte-encoded {dtype} tensors")
        return op

    class _P2PHandle:
        def __init__(self, event: torch.cuda.Event, comm: "PyNcclCommunicator"):
            self.event = event
            self.comm = comm

        def _check_error(self) -> None:
            if not self.comm.disabled:
                self.comm.nccl.check_async_error(self.comm.comm)

        def is_completed(self) -> bool:
            self._check_error()
            return self.event.query()

        def wait(self, timeout: timedelta | None = None) -> bool:
            self._check_error()
            self.event.wait(torch.cuda.current_stream(self.comm.device))
            if timeout is not None:
                deadline = time.monotonic() + timeout.total_seconds()
                while not self.is_completed():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for NCCL transfer")
                    time.sleep(0.001)
            return True


class PyNcclCommunicator:
    # None for communicators built via `from_unique_id_bytes` (no process group).
    group: ProcessGroup | StatelessProcessGroup | None

    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
    ):
        """Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bound to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.

        """
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception:
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False
        self._suspended = False

        self.nccl_version = self.nccl.ncclGetRawVersion()
        if self.rank == 0:
            # get the unique id from NCCL
            self.unique_id = self.nccl.ncclGetUniqueId()
            logger.info_once("vLLM is using nccl==%s", self.nccl.ncclGetVersion())
        else:
            # construct an empty unique id
            self.unique_id = ncclUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        self._init_comm(device)

    def _init_comm(self, device: int | str | torch.device) -> None:
        """Create the communicator on `device` from the already-resolved
        `self.unique_id` / `self.rank` / `self.world_size`, then run the
        one-element warm-up all_reduce. Shared by `__init__` and
        `from_unique_id_bytes` so the init handshake stays identical on both.
        """
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        # Streams with their own communicator; the others use self.comm.
        self._stream_comms: dict[int, PyNcclCommunicator] = {}
        if sys.platform == "win32":
            self._p2p_stream: torch.cuda.Stream | None = None
        with torch.accelerator.device_index(device.index):
            self.comm: ncclComm_t = self.nccl.ncclCommInitRank(
                self.world_size, self.unique_id, self.rank
            )

            if _warmup_deferred():
                return

            stream = current_stream()
            # A small all_reduce for warmup.
            data = torch.zeros(1, device=device)
            self.all_reduce(data)
            stream.synchronize()
            del data

    @classmethod
    def from_unique_id_bytes(
        cls,
        unique_id_bytes: bytes,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        library_path: str | None = None,
    ) -> "PyNcclCommunicator":
        """Build a communicator from pre-shared `ncclUniqueId` bytes.

        For peers that cannot join a `StatelessProcessGroup` / TCPStore (e.g. a
        torch-free JAX trainer): every rank passes the same id, minted once via
        `ncclGetUniqueId` and shared out of band. There is no barrier, so all
        ranks must enter init concurrently or `ncclCommInitRank` hangs.

        Warm-up handshake: immediately after `ncclCommInitRank` this issues a
        one-element `all_reduce` (mirroring `__init__`). It is a collective,
        so every peer -- including a foreign, non-vLLM rank -- must issue a
        matching one-element `all_reduce` before any other collective, or all
        ranks deadlock.
        """
        if len(unique_id_bytes) != NCCL_UNIQUE_ID_BYTES:
            raise ValueError(
                f"expected a {NCCL_UNIQUE_ID_BYTES}-byte NCCL unique id, "
                f"got {len(unique_id_bytes)} bytes"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")

        self = cls.__new__(cls)
        self.rank = rank
        self.world_size = world_size
        self.group = None

        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return self
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception as e:
            # Unlike the TCPStore path, silently disabling here leaves the peer
            # blocked in ncclCommInitRank until timeout. The caller explicitly
            # asked to join from a unique id, so fail loudly instead.
            raise RuntimeError(
                "failed to load the NCCL library for unique-id rendezvous"
            ) from e

        self.available = True
        self.disabled = False
        self.nccl_version = self.nccl.ncclGetRawVersion()
        self.unique_id = self.nccl.unique_id_from_bytes(unique_id_bytes)
        self._init_comm(device)
        return self

    def destroy(self):
        if self.available and not self.disabled:
            for stream_comm in self._stream_comms.values():
                stream_comm.destroy()
            # ncclCommAbort can block until all CUDA graphs that
            # captured NCCL ops on this comm are destroyed — and
            # those graphs are released later in this same main-
            # thread teardown, so a direct call here self-deadlocks.
            # Run it in a daemon thread with a timeout: the main
            # thread proceeds, the graphs drop, and the abort returns.
            # The thread must not reference self: if it outlives the join
            # and finishes during interpreter shutdown, freeing self.group
            # there releases the GIL in a C++ destructor and aborts.
            nccl, comm, device_index = self.nccl, self.comm, self.device.index

            def _abort():
                with torch.accelerator.device_index(device_index):
                    nccl.ncclCommAbort(comm)

            abort_thread = threading.Thread(target=_abort, daemon=True)
            abort_thread.start()
            abort_thread.join(timeout=5.0)
            self.available = False
            self.disabled = True

    def bind_stream(self, stream: torch.cuda.Stream) -> None:
        """Give the collectives issued on `stream` their own communicator, so
        they never share one with collectives on a concurrent stream. Collective."""
        if sys.platform == "win32" and not self.disabled:
            stream = self._cuda_stream(stream)
        if self.disabled or stream.cuda_stream in self._stream_comms:
            return
        assert self.group is not None
        self._stream_comms[stream.cuda_stream] = PyNcclCommunicator(
            self.group, self.device
        )

    def _comm_for(self, stream) -> ncclComm_t:
        stream_comm = self._stream_comms.get(stream.cuda_stream)
        return self.comm if stream_comm is None else stream_comm.comm

    if sys.platform == "win32":

        def _cuda_stream(self, stream: torch.Stream) -> torch.cuda.Stream:
            if not isinstance(stream, torch.Stream):
                raise TypeError("Expected a torch.Stream")
            if stream.device != self.device:
                raise ValueError("Stream device must match communicator device")
            if isinstance(stream, torch.cuda.Stream):
                return stream
            return torch.cuda.ExternalStream(stream.native_handle, device=self.device)

        def _validate_buffers(
            self, src: torch.Tensor, dst: torch.Tensor, count: int | None = None
        ) -> None:
            if src.device != self.device or dst.device != self.device:
                raise ValueError("Buffers must be on the communicator device")
            if src.dtype != dst.dtype:
                raise ValueError("Input and output dtypes must match")
            if count is not None and dst.numel() != count:
                raise ValueError(f"Expected {count} output elements, got {dst.numel()}")
            if not src.is_contiguous() or not dst.is_contiguous():
                raise ValueError("NCCL buffers must be contiguous")

        def _validate_shard(
            self, full: torch.Tensor, shard: torch.Tensor, sizes: list[int]
        ) -> None:
            self._validate_buffers(full, shard)
            if not full.ndim:
                raise ValueError("Cannot split a scalar")
            _validate_splits(sizes, self.world_size, full.shape[0])
            if shard.shape != (sizes[self.rank], *full.shape[1:]):
                raise ValueError("Shard shape must match this rank's split")

        def _validate_peer(self, rank: int) -> None:
            if not isinstance(rank, int) or not 0 <= rank < self.world_size:
                raise ValueError(f"Invalid NCCL group rank {rank}")

        def end_failed_group(self) -> None:
            # Balance the thread-local NCCL group without masking the failure.
            with contextlib.suppress(Exception):
                self.group_end()

        @contextlib.contextmanager
        def grouped(self):
            self.group_start()
            try:
                yield
            except BaseException:
                self.end_failed_group()
                raise
            self.group_end()

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> torch.Tensor:
        if self.disabled:
            return None
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )

        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_buffers(in_tensor, out_tensor, in_tensor.numel())
            op = _reduction_op(in_tensor.dtype, op)
        self.nccl.ncclAllReduce(
            buffer_type(in_tensor.data_ptr()),
            buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            ncclDataTypeEnum.from_torch(in_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )
        return out_tensor

    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_buffers(
                input_tensor, output_tensor, input_tensor.numel() * self.world_size
            )
        self.nccl.ncclAllGather(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_shard(output_tensor, input_tensor, sizes)
            ncclDataTypeEnum.from_torch(input_tensor.dtype)
        assert output_tensor.shape[0] == sum(sizes)
        split_offset = 0
        self.nccl.ncclGroupStart()
        try:
            for root, split_size in enumerate(sizes):
                dst_slice = output_tensor[split_offset : split_offset + split_size]
                self.nccl.ncclBroadcast(
                    buffer_type(input_tensor.data_ptr()),
                    buffer_type(dst_slice.data_ptr()),
                    dst_slice.numel(),
                    ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    root,
                    self._comm_for(stream),
                    cudaStream_t(stream.cuda_stream),
                )
                split_offset += split_size
        except BaseException:
            if sys.platform == "win32":
                self.end_failed_group()
            raise
        self.nccl.ncclGroupEnd()

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_buffers(
                output_tensor, input_tensor, output_tensor.numel() * self.world_size
            )
            op = _reduction_op(input_tensor.dtype, op)
        self.nccl.ncclReduceScatter(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            output_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()

        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_shard(input_tensor, output_tensor, sizes)
            op = _reduction_op(input_tensor.dtype, op)
            ncclRedOpTypeEnum.from_torch(op)
        split_offset = 0
        self.nccl.ncclGroupStart()
        try:
            for root, split_size in enumerate(sizes):
                chunk = input_tensor[split_offset : split_offset + split_size, ...]
                self.nccl.ncclReduce(
                    buffer_type(chunk.data_ptr()),
                    buffer_type(output_tensor.data_ptr()),
                    chunk.numel(),
                    ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    ncclRedOpTypeEnum.from_torch(op),
                    root,
                    self._comm_for(stream),
                    cudaStream_t(stream.cuda_stream),
                )
                split_offset += split_size
        except BaseException:
            if sys.platform == "win32":
                self.end_failed_group()
            raise
        self.nccl.ncclGroupEnd()

    def reduce(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_peer(root)
            self._validate_buffers(input_tensor, output_tensor, input_tensor.numel())
            op = _reduction_op(input_tensor.dtype, op)
        self.nccl.ncclReduce(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            root,
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    def scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        root: int = 0,
        stream=None,
    ):
        if self.disabled:
            return
        assert output_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the output tensor is on {output_tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            stream = self._cuda_stream(stream)
            self._validate_peer(root)
            self._validate_shard(input_tensor, output_tensor, sizes)
            ncclDataTypeEnum.from_torch(input_tensor.dtype)
        self.nccl.ncclGroupStart()
        try:
            if self.rank == root:
                split_offset = 0
                for dst, split_size in enumerate(sizes):
                    if split_size == 0:
                        continue

                    chunk = input_tensor[split_offset : split_offset + split_size, ...]
                    if dst == root:
                        output_tensor.copy_(chunk)
                    else:
                        self.send(chunk, dst, stream)
                    split_offset += split_size
            elif sizes[self.rank] > 0:
                self.recv(output_tensor, root, stream)
        except BaseException:
            if sys.platform == "win32":
                self.end_failed_group()
            raise
        self.nccl.ncclGroupEnd()

    if sys.platform == "win32":

        def gather(
            self,
            output_list: list[torch.Tensor] | None,
            input_tensor: torch.Tensor,
            dst: int = 0,
            stream: torch.Stream | None = None,
        ):
            if self.disabled:
                return
            assert input_tensor.device == self.device, (
                f"this nccl communicator is created to work on {self.device}, "
                f"but the input tensor is on {input_tensor.device}"
            )
            stream = self._cuda_stream(current_stream() if stream is None else stream)
            self._validate_peer(dst)
            ncclDataTypeEnum.from_torch(input_tensor.dtype)
            if self.rank == dst:
                if output_list is None or len(output_list) != self.world_size:
                    raise ValueError("Expected one gather output per rank")
                for t in output_list:
                    if (
                        t.device != self.device
                        or t.dtype != input_tensor.dtype
                        or t.shape != input_tensor.shape
                        or not t.is_contiguous()
                    ):
                        raise ValueError(
                            "Gather outputs must be contiguous and match the "
                            "input device, dtype and shape"
                        )
            elif output_list:
                raise ValueError("Only the gather destination may supply outputs")
            if not input_tensor.numel():
                return
            with torch.cuda.stream(stream):
                input_tensor.record_stream(stream)
                if self.rank == dst:
                    assert output_list is not None
                    with self.grouped():
                        for src, tensor in enumerate(output_list):
                            tensor.record_stream(stream)
                            if src != dst:
                                self.recv(tensor, src, stream)
                    output_list[dst].copy_(input_tensor)
                else:
                    buf = input_tensor.contiguous()
                    with self.grouped():
                        self.send(buf, dst, stream)

        def _split_counts(
            self, tensor: torch.Tensor, splits: list[int] | None
        ) -> list[int]:
            if tensor.ndim == 0:
                raise ValueError("Cannot split a scalar")
            rows = tensor.shape[0]
            if not splits:
                if rows % self.world_size:
                    raise ValueError("Equal splits must divide dimension zero")
                return [tensor.numel() // self.world_size] * self.world_size
            _validate_splits(splits, self.world_size, rows)
            width = tensor.numel() // rows if rows else 0
            return [n * width for n in splits]

    def all_to_all_single(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        stream=None,
    ):
        """All-to-all along dim 0, like `torch.distributed.all_to_all_single`:
        the next `input_split_sizes[i]` rows of `input_tensor` go to rank i, and
        the next `output_split_sizes[i]` rows of `output_tensor` come from it.
        CUDA graph capturable for split sizes fixed at capture.
        """
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if sys.platform == "win32":
            self._validate_buffers(input_tensor, output_tensor)
            send_counts = self._split_counts(input_tensor, input_split_sizes)
            recv_counts = self._split_counts(output_tensor, output_split_sizes)
            if not input_split_sizes and not output_split_sizes:
                if send_counts != recv_counts:
                    raise ValueError("Equal splits require matching element counts")
            stream = self._cuda_stream(current_stream() if stream is None else stream)
            ncclDataTypeEnum.from_torch(input_tensor.dtype)
            send = input_tensor.view(-1)
            recv = output_tensor.view(-1)
            send_offset = recv_offset = 0
            with self.grouped():
                for peer, (n, m) in enumerate(zip(send_counts, recv_counts)):
                    if n:
                        self.send(send.narrow(0, send_offset, n), peer, stream)
                    if m:
                        self.recv(recv.narrow(0, recv_offset, m), peer, stream)
                    send_offset += n
                    recv_offset += m
            return
        assert input_tensor.is_contiguous() and output_tensor.is_contiguous()
        if stream is None:
            stream = current_stream()
        nccl_stream = cudaStream_t(stream.cuda_stream)
        nccl_dtype = ncclDataTypeEnum.from_torch(input_tensor.dtype)
        row_numel = input_tensor[0].numel() if input_tensor.dim() > 1 else 1
        row_bytes = row_numel * input_tensor.element_size()
        send_ptr = input_tensor.data_ptr()
        recv_ptr = output_tensor.data_ptr()
        self.nccl.ncclGroupStart()
        for peer in range(self.world_size):
            send_rows = input_split_sizes[peer]
            recv_rows = output_split_sizes[peer]
            if send_rows > 0:
                self.nccl.ncclSend(
                    buffer_type(send_ptr),
                    send_rows * row_numel,
                    nccl_dtype,
                    peer,
                    self._comm_for(stream),
                    nccl_stream,
                )
            if recv_rows > 0:
                self.nccl.ncclRecv(
                    buffer_type(recv_ptr),
                    recv_rows * row_numel,
                    nccl_dtype,
                    peer,
                    self._comm_for(stream),
                    nccl_stream,
                )
            send_ptr += send_rows * row_bytes
            recv_ptr += recv_rows * row_bytes
        self.nccl.ncclGroupEnd()

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            self._validate_peer(dst)
            stream = self._cuda_stream(stream)
            if not tensor.is_contiguous():
                raise ValueError("NCCL send requires a contiguous buffer")
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclSend(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            dst,
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            self._validate_peer(src)
            stream = self._cuda_stream(stream)
            if not tensor.is_contiguous():
                raise ValueError("NCCL receive requires a contiguous buffer")
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclRecv(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            src,
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    if sys.platform == "win32":

        def batch_p2p(
            self,
            ops: list[tuple[bool, torch.Tensor, int]],
            stream: torch.Stream | None,
        ) -> None:
            stream = self._cuda_stream(current_stream() if stream is None else stream)
            for _, tensor, peer in ops:
                self._validate_peer(peer)
                if tensor.device != self.device or not tensor.is_contiguous():
                    raise ValueError("Expected a contiguous tensor on the NCCL device")
                ncclDataTypeEnum.from_torch(tensor.dtype)
            with self.grouped():
                for send, tensor, peer in ops:
                    if send:
                        self.send(tensor, peer, stream)
                    else:
                        self.recv(tensor, peer, stream)

        def _async_p2p(
            self, tensor: torch.Tensor, peer: int, *, send: bool
        ) -> _P2PHandle:
            if self._p2p_stream is None:
                self._p2p_stream = torch.cuda.Stream(device=self.device)
            stream = self._p2p_stream
            stream.wait_stream(torch.cuda.current_stream(self.device))
            tensor.record_stream(stream)
            # Tensor dictionaries carry the dtype separately. Transfer bytes even
            # for dtypes without an NCCL equivalent, including bool and int16.
            with torch.cuda.stream(stream):
                buf = tensor.contiguous()
                data = buf.unsqueeze(-1).view(torch.uint8)
                if send:
                    self.send(data, peer, stream)
                else:
                    self.recv(data, peer, stream)
                    if buf is not tensor:
                        tensor.copy_(buf)
                return _P2PHandle(stream.record_event(), self)

        def isend(self, tensor: torch.Tensor, dst: int) -> _P2PHandle:
            return self._async_p2p(tensor, dst, send=True)

        def irecv(self, tensor: torch.Tensor, src: int) -> _P2PHandle:
            return self._async_p2p(tensor, src, send=False)

        def broadcast_tensor(self, tensor: torch.Tensor, src: int) -> None:
            buf = tensor.contiguous()
            self.broadcast(buf.unsqueeze(-1).view(torch.uint8), src)
            if self.rank != src and buf is not tensor:
                tensor.copy_(buf)

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = current_stream()
        if sys.platform == "win32":
            self._validate_peer(src)
            stream = self._cuda_stream(stream)
            if not tensor.is_contiguous():
                raise ValueError("NCCL broadcast requires a contiguous buffer")
        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        self.nccl.ncclBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self._comm_for(stream),
            cudaStream_t(stream.cuda_stream),
        )

    def group_start(self):
        self.nccl.ncclGroupStart()

    def group_end(self):
        self.nccl.ncclGroupEnd()

    def register_comm_window(self, tensor: torch.Tensor):
        return self.nccl.ncclCommWindowRegister(
            self.comm,
            buffer_type(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            1,
        )

    def register_comm_window_raw(self, ptr: int, size: int):
        return self.nccl.ncclCommWindowRegister(self.comm, buffer_type(ptr), size, 1)

    def deregister_comm_window(self, window):
        return self.nccl.ncclCommWindowDeregister(self.comm, window)

    def suspend(self):
        """Release comm GPU memory (collective, idempotent); keeps topology."""
        if self.disabled or self._suspended:
            return
        if not self.nccl.has_symbol("ncclCommSuspend"):
            logger.warning_once(
                "ncclCommSuspend is not available in the loaded NCCL/RCCL "
                "library (requires NCCL >= 2.29.7); skipping communicator "
                "memory suspension."
            )
            return
        for stream_comm in self._stream_comms.values():
            stream_comm.suspend()
        self.nccl.ncclCommSuspend(self.comm, _NCCL_SUSPEND_MEM)
        self._suspended = True

    def resume(self):
        """Restore a suspended comm (collective); no-op unless suspended."""
        if self.disabled or not self._suspended:
            return
        for stream_comm in self._stream_comms.values():
            stream_comm.resume()
        self.nccl.ncclCommResume(self.comm)
        self._suspended = False

    def batch_isend_irecv(self, p2p_ops: list, stream=None):
        if self.disabled:
            return
        if sys.platform == "win32":
            ops = []
            for op in p2p_ops:
                if op.op not in (dist.isend, dist.irecv):
                    raise ValueError(f"Unsupported P2P operation: {op.op}")
                ops.append((op.op is dist.isend, op.tensor, op.group_peer))
            if ops:
                self.batch_p2p(ops, stream)
            return
        if stream is None:
            stream = current_stream()
        self.group_start()
        for op in p2p_ops:
            if op.op is torch.distributed.isend:
                self.send(op.tensor, op.group_peer, stream)
            elif op.op is torch.distributed.irecv:
                self.recv(op.tensor, op.group_peer, stream)

        self.group_end()
