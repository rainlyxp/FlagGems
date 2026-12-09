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

import logging

import torch
import triton

import flag_gems
from flag_gems.ops._fused_dropout import (
    _fused_dropout_kernel_ascend_32 as _fused_dropout_kernel_1d,
)
from flag_gems.ops._fused_dropout import _get_rng_bridge
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@torch.compiler.disable
def _fused_dropout(self, p, generator=None):
    """Dropout with keep probability and a Generator-backed Philox stream.

    Kunlunxin override: the generic (BLOCK, 4) broadcast kernel lowers to
    nondeterministic code on the XPU compiler (mask and output disagree on a
    few lanes per launch). The 1-D word-lane variant is deterministic.
    """
    logger.debug("GEMS_KUNLUNXIN _FUSED_DROPOUT")
    if self.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise RuntimeError("_fused_dropout supports floating-point inputs only")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("_fused_dropout generator must be a torch.Generator")
        if generator.device != self.device:
            raise RuntimeError(
                "_fused_dropout generator device does not match input device"
            )
    output = torch.empty_like(self)
    mask = torch.empty_like(self, dtype=torch.uint8)
    n = self.numel()
    if n == 0:
        return self.clone(), mask
    with torch_device_fn.device(self.device):
        capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("_fused_dropout does not support graph capture")
        if generator is None:
            generator = torch_device_fn.default_generators[self.device.index]
        seed, offset = _get_rng_bridge().reserve(generator, self.device, n)
        flat = self.stride() == output.stride()
        _fused_dropout_kernel_1d[(triton.cdiv(n, 1024),)](
            self,
            output,
            mask,
            n,
            seed,
            offset,
            p,
            () if flat else tuple(self.shape),
            () if flat else self.stride(),
            () if flat else output.stride(),
            flat,
            BLOCK=256,
            enable_fp_fusion=False,
        )
    return output, mask
