# Copyright 2026, The FlagOS Contributors.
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
"""Kunlunxin override for ``aten::slow_conv_dilated2d``.

``slow_conv_dilated2d`` is the dilated, ``groups == 1`` cross-correlation path
of ``conv2d`` with an optional bias.  The generic KernelGen implementation
re-implements the math with ``tl.dot`` tap loops that are unusable on XPU: the
bf16 path crashes with an illegal memory access (error 700) and every dtype
benchmarks around 0.03x because the tap-gather loop never reaches the matrix
engine.  This override routes the operator through the vendored ``conv2d``
implementation (``_kunlunxin.ops.conv2d``), which carries the XPU fast path and
Triton kernels, while keeping ATen semantics for 3-D unbatched input, negative
padding, empty channels and ``out=`` resizing.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.slow_conv_dilated2d import _validate

from .add import add as _vendor_add
from .mm import mm as _vendor_mm

logger = logging.getLogger(__name__)


@triton.jit
def _im2col_kernel(
    x_ptr,
    out_ptr,
    C,
    H,
    W,
    H_OUT,
    W_OUT,
    KH: tl.constexpr,
    KW: tl.constexpr,
    K_TOT,
    M,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Gather the convolution taps into a pixel-major (M, K_TOT) fp32 matrix."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    n = offs_m // (H_OUT * W_OUT)
    rem = offs_m % (H_OUT * W_OUT)
    oh = rem // W_OUT
    ow = rem % W_OUT

    offs_k = tl.arange(0, BLOCK_K)
    for k0 in range(0, K_TOT, BLOCK_K):
        kk = k0 + offs_k
        k_ok = kk < K_TOT
        ci = kk // (KH * KW)
        r = kk - ci * (KH * KW)
        kii = r // KW
        kjj = r - kii * KW
        ih = oh[:, None] * SH - PH + kii[None, :] * DH
        iw = ow[:, None] * SW - PW + kjj[None, :] * DW
        in_b = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        x_off = ((n[:, None] * C + ci[None, :]) * H + ih) * W + iw
        val = tl.load(
            x_ptr + x_off, mask=mask_m[:, None] & k_ok[None, :] & in_b, other=0.0
        )
        tl.store(
            out_ptr + offs_m[:, None] * K_TOT + kk[None, :],
            val.to(tl.float32),
            mask=mask_m[:, None] & k_ok[None, :],
        )


def _im2col_conv(x, w, b, stride, padding, dilation):
    """Explicit im2col + fp32 GEMM; faster than the tap-loops on every shape."""
    n, c, h, ww = x.shape
    co, _c, kh, kw = w.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    h_out = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    w_out = (ww + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    k_tot = c * kh * kw
    m = n * h_out * w_out
    im = torch.empty((m, k_tot), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, 64),)
    _im2col_kernel[grid](
        x,
        im,
        c,
        h,
        ww,
        h_out,
        w_out,
        KH=kh,
        KW=kw,
        K_TOT=k_tot,
        M=m,
        SH=sh,
        SW=sw,
        PH=ph,
        PW=pw,
        DH=dh,
        DW=dw,
        BLOCK_M=64,
        BLOCK_K=128,
    )
    w2 = w.reshape(co, k_tot).t().contiguous()
    y = _vendor_mm(im, w2)
    if b is not None:
        y = _vendor_add(y, b.reshape(1, co))
    return y.reshape(n, h_out, w_out, co).permute(0, 3, 1, 2).contiguous()


def _projection(x, w, b):
    """A 1x1 unit-stride unpadded convolution is a plain GEMM over ``C_in``."""
    n, c, h, ww = x.shape
    co = w.shape[0]
    # Pixel-major view (N*H*W, C_in): a plain row-major reshape would group
    # (channel, height) planes instead of pixels.
    x2 = x.permute(0, 2, 3, 1).reshape(n * h * ww, c)
    w2 = w.reshape(co, c).t().contiguous()
    if x.dtype in (torch.float16, torch.bfloat16):
        # The vendored low-precision GEMM accumulates in the input dtype, which
        # drifts beyond the low-precision tolerance; fp32 GEMM costs the same
        # here and rounds once on store.
        y = _vendor_mm(x2.float(), w2.float()).to(x.dtype)
    else:
        y = _vendor_mm(x2, w2)
    if b is not None:
        y = _vendor_add(y, b.reshape(1, co))
    return y.reshape(n, h, ww, co).permute(0, 3, 1, 2).contiguous()


def _run(self, weight, kernel_size, bias, stride, padding, dilation, out):
    """Shared body of the value-returning and ``.out`` entry points.

    Argument defaults mirror ATen: the dispatcher elides schema-default
    arguments, so they arrive as ``None`` and are filled in here, like the
    generic implementation does.
    """
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    (
        _k_h,
        _k_w,
        _s_h,
        _s_w,
        _p_h,
        _p_w,
        _d_h,
        _d_w,
        h_out,
        w_out,
        unbatched,
    ) = _validate(self, weight, kernel_size, bias, stride, padding, dilation, out)

    x = self
    caller_out = None
    if unbatched:
        x = x.unsqueeze(0)
        if out is not None:
            caller_out = out
            out = out.unsqueeze(0)

    # The vendored conv2d consumes plain NCHW-ordered, contiguous operands; a
    # channels-last or transposed view is materialised here so the downstream
    # kernels never see an unexpected layout.
    if not x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous(memory_format=torch.contiguous_format)
    if not weight.is_contiguous():
        weight = weight.contiguous()

    # ATen negative padding crops the border instead of zero-extending it; the
    # vendored conv2d rejects negative pads, so crop here and run unpadded (the
    # output size formula is identical for a ``-p``-cropped input).
    if _p_h < 0 or _p_w < 0:
        x = x[..., -_p_h : x.shape[-2] + _p_h, -_p_w : x.shape[-1] + _p_w]
        x = x.contiguous()
        padding = [0, 0]

    if out is None:
        out = torch.empty(
            (x.shape[0], weight.shape[0], h_out, w_out),
            device=x.device,
            dtype=x.dtype,
        )

    # A purely empty problem never reaches the kernel layers.
    if out.numel() == 0:
        res = out
    elif (
        _k_h == 1
        and _k_w == 1
        and _s_h == 1
        and _s_w == 1
        and _p_h == 0
        and _p_w == 0
        and _d_h == 1
        and _d_w == 1
    ):
        # 1x1 unit-stride unpadded projection: a plain GEMM over C_in, which is
        # an order of magnitude faster than the generic conv paths here.
        res = _projection(x, weight, bias)
    else:
        # Explicit im2col + fp32 GEMM: every measured shape beats both the
        # vendored conv paths (the capture/replay fast path and `Conv2d.apply`).
        res = _im2col_conv(x, weight, bias, stride, padding, dilation)
        # ``out`` may be a non-contiguous destination (e.g. a transposed view);
        # ``copy_`` writes through the caller's strides without touching layout.
    if res.data_ptr() != out.data_ptr():
        out.copy_(res)
        res = out

    if unbatched:
        if caller_out is not None:
            if res.data_ptr() != caller_out.data_ptr():
                raise RuntimeError("out buffer was not written in place")
            return caller_out
        return res.squeeze(0)
    return res


def slow_conv_dilated2d(
    self,
    weight,
    kernel_size,
    bias=None,
    stride=None,
    padding=None,
    dilation=None,
    out=None,
):
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)


def slow_conv_dilated2d_out(
    self,
    weight,
    kernel_size,
    bias=None,
    stride=None,
    padding=None,
    dilation=None,
    *,
    out,
):
    logger.debug("GEMS_KUNLUNXIN SLOW_CONV_DILATED2D_OUT")
    return _run(self, weight, kernel_size, bias, stride, padding, dilation, out)
