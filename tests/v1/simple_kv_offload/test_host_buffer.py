# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import mmap
import sys

import pytest

from vllm.v1.simple_kv_offload.host_buffer import (
    alloc_host_buffer,
    parse_hugepage_size,
)

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "win32"), reason="Linux or Windows memory APIs"
)


@pytest.mark.parametrize(
    "value,expected",
    [(None, None), ("none", None), ("2MB", 2 << 20), ("1gb", 1 << 30)],
)
def test_parse_hugepage_size(value, expected):
    assert parse_hugepage_size(value) == expected


def test_parse_hugepage_size_rejects_unknown():
    with pytest.raises(ValueError, match="cpu_hugepage_block_size"):
        parse_hugepage_size("4KB")


def test_buffer_rounds_up_to_whole_pages():
    buf = alloc_host_buffer(mmap.PAGESIZE + 1)
    assert buf.nbytes == 2 * mmap.PAGESIZE


@pytest.mark.skipif(
    not hasattr(mmap, "MADV_DONTDUMP"), reason="requires MADV_DONTDUMP"
)
@pytest.mark.parametrize("hugetlb", [False, True])
def test_buffer_is_left_out_of_core_dumps(hugetlb, hugepage_with_free):
    from tests.utils import core_dumped_bytes

    page = hugepage_with_free(1) if hugetlb else None
    buf = alloc_host_buffer(3 * mmap.PAGESIZE, page)
    start = buf.data_ptr()
    assert core_dumped_bytes(start, start + buf.nbytes) == 0


def test_buffers_are_zeroed_writable_and_independent():
    first = alloc_host_buffer(mmap.PAGESIZE + 1)
    second = alloc_host_buffer(mmap.PAGESIZE + 1)
    assert first.count_nonzero().item() == 0
    first.fill_(37)
    assert (first == 37).all().item()
    assert second.count_nonzero().item() == 0


def test_hugepage_buffer_takes_pages_from_the_pool(free_hugepages, hugepage_with_free):
    if sys.platform == "win32":
        with pytest.raises(ValueError, match="huge pages.*Windows"):
            alloc_host_buffer(mmap.PAGESIZE, 2 << 20)
        return
    page = hugepage_with_free(2)
    free = free_hugepages(page)
    buf = alloc_host_buffer(page + 1, page)
    assert buf.nbytes == 2 * page
    assert free_hugepages(page) <= free - 2


@pytest.mark.parametrize("page", [2 << 20, 1 << 30])
def test_hugepage_buffer_fails_closed_when_pool_is_short(free_hugepages, page):
    if sys.platform == "win32":
        with pytest.raises(ValueError, match="huge pages.*Windows"):
            alloc_host_buffer(page, page)
        return
    free = free_hugepages(page)
    if free < 0:
        pytest.skip(f"no {page >> 20} MiB hugepage pool")
    with pytest.raises(RuntimeError, match="Cannot map"):
        alloc_host_buffer((free + 1) * page, page)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NUMA host buffer")
def test_windows_alloc_host_buffer_with_numa_node():
    buf = alloc_host_buffer(mmap.PAGESIZE + 1, numa_node=0)
    assert buf.nbytes == 2 * mmap.PAGESIZE
    assert buf.count_nonzero().item() == 0
    buf.fill_(19)
    assert (buf == 19).all().item()

    with pytest.raises(RuntimeError, match="Cannot allocate"):
        alloc_host_buffer(mmap.PAGESIZE, numa_node=9999)

