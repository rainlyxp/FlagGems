# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry

logger = logging.getLogger(__name__)


def _prune_frobenius_norm_configs(configs, named_args, **kwargs):
    """XPU-safe config pruning.

    The generic rules skip per-program loop blowups, but on the XPU compiler a
    BLOCK_N much larger than the reduced extent leaves mostly-masked columns
    that can hang or crash the fp16 lowering (observed: BLOCK_N=1024 with
    N<=1024). Cap the tile width at the reduction extent; N == 1 never reaches
    the 2-D kernel (handled by the 1-D abs path).
    """
    N = named_args["N"]
    if N > 1024:
        return [c for c in configs if c.kwargs["BLOCK_N"] == 1024]
    max_bn = triton.next_power_of_2(N)
    keep = [c for c in configs if c.kwargs["BLOCK_N"] <= max_bn]
    if N > 64:
        # avoid tiny tiles (BLOCK_N=2/4) looping N/BLOCK_N times for wide rows
        keep = [c for c in keep if c.kwargs["BLOCK_N"] >= 16]
    return keep or configs


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("frobenius_norm"),
    key=["M", "N"],
    prune_configs_by={"early_config_prune": _prune_frobenius_norm_configs},
    **(
        {"cache_results": True}
        if "cache_results" in inspect.signature(triton.autotune).parameters
        else {}
    ),
)
@triton.jit
def frobenius_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    inp_dtype = X.type.element_ty
    if inp_dtype == tl.float64:
        acc_dtype = tl.float64
    else:
        acc_dtype = tl.float32
    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc_dtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        # The XPU compiler corrupts masked loads for several (BLOCK_N, N,
        # dtype) combinations (garbage instead of `other`, or a compile crash
        # packing masked lanes). Clamp the column to a valid index and zero
        # the contribution explicitly so the load is never column-masked.
        safe_cols = tl.where(col_mask, cols, 0)
        a = tl.load(X + safe_cols, mask=row_mask, other=0.0).to(acc_dtype)
        a = tl.where(col_mask, a, 0.0)
        _sum += a * a
    sum = tl.sum(_sum, axis=1)
    out = tl.sqrt(sum)[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit
def frobenius_norm_abs_kernel(X, Out, M, BLOCK: tl.constexpr):
    # N == 1: frobenius_norm degenerates to |x| per row. A 1-D kernel avoids
    # the 2-D masked-load lowering that crashes the XPU compiler for fp16
    # with BLOCK_N > N == 1.
    pid = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = pid < M
    x = tl.load(X + pid, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + pid, tl.abs(x), mask=mask)


def frobenius_norm(x, dim, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN FROBENIUS_NORM")
    dtype = x.dtype
    assert dtype in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.float64,
    ), f"frobenius_norm not implemented for {dtype}"

    shape = list(x.shape)
    dim = [d % x.ndim for d in dim]
    if len(set(dim)) != len(dim):
        raise RuntimeError(f"dim {dim} appears multiple times in the list of dims")
    x = dim_compress(x, dim)
    N = 1
    for i in dim:
        N *= shape[i]
        shape[i] = 1
    M = x.numel() // N if N > 0 else 0

    if N == 0 or M == 0:
        out = torch.zeros(shape, dtype=dtype, device=x.device)
    else:
        with torch_device_fn.device(x.device):
            out = torch.empty(shape, dtype=dtype, device=x.device)
            if N == 1:
                grid = lambda META: (triton.cdiv(M, META["BLOCK"]),)
                frobenius_norm_abs_kernel[grid](x, out, M, BLOCK=1024)
            else:
                grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)
                frobenius_norm_kernel[grid](x, out, M, N)

    if not keepdim:
        out = out.squeeze(dim=dim)
    return out
