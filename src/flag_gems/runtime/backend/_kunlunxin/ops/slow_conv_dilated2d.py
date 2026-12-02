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

from flag_gems.ops.slow_conv_dilated2d import _validate

from .conv2d import conv2d as _vendor_conv2d

logger = logging.getLogger(__name__)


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
    else:
        res = _vendor_conv2d(x, weight, bias, stride, padding, dilation, groups=1)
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
