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
"""Kunlunxin override for ``aten::cudnn_grid_sampler_backward``.

cuDNN exposes exactly one configuration (bilinear interpolation, zero padding,
``align_corners=True``), which is what the generic implementation hardcodes.
On XPU the generic kernel fails to compile (a mixed-precision ``tl.sum`` reduce
inside the channel loop trips ``arith.addf`` type inference in the XPU lowering)
and mis-computes the 1x1-output shapes, so this override routes the operator
through the vendored ``grid_sampler_2d_backward`` implementation
(``_kunlunxin.ops.grid_sampler_2d_backward``) with the fixed cuDNN options.
ATen argument validation and the ``.out`` resize/dtype contract are kept from
the generic module so the dispatcher-facing semantics stay unchanged.
"""

import logging

from flag_gems.ops.cudnn_grid_sampler_backward import _check_inputs, _prepare_out

from .grid_sampler_2d_backward import grid_sampler_2d_backward as _vendor_gs2db

logger = logging.getLogger(__name__)


def cudnn_grid_sampler_backward(input, grid, grad_output):
    logger.debug("GEMS_KUNLUNXIN CUDNN_GRID_SAMPLER_BACKWARD")
    _check_inputs(input, grid, grad_output)

    # The vendored path computes in float32 and casts on store; the caller
    # expects the input dtype on both outputs.
    grad_input, grad_grid = _vendor_gs2db(
        grad_output, input, grid, 0, 0, True, [True, True]
    )
    return grad_input.to(input.dtype), grad_grid.to(grid.dtype)


def cudnn_grid_sampler_backward_out(input, grid, grad_output, out0, out1):
    logger.debug("GEMS_KUNLUNXIN CUDNN_GRID_SAMPLER_BACKWARD_OUT")
    _check_inputs(input, grid, grad_output)
    out0 = _prepare_out(out0, input.shape, input.dtype, input.device, "grad_input")
    out1 = _prepare_out(out1, grid.shape, grid.dtype, grid.device, "grad_grid")

    grad_input, grad_grid = cudnn_grid_sampler_backward(input, grid, grad_output)
    out0.copy_(grad_input)
    out1.copy_(grad_grid)
    return out0, out1
