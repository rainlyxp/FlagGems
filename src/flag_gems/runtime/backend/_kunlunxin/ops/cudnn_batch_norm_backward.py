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

from .batch_norm import batch_norm_backward

logger = logging.getLogger(__name__)


def cudnn_batch_norm_backward(
    input,
    grad_output,
    weight,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_var=None,
    epsilon=1e-5,
    reserveSpace=None,
):
    """CUDNN batch-norm backward using saved training statistics on XPU.

    Per the ATen cudnn contract the sixth saved-statistics argument is the
    inverse standard deviation, not the variance. Passing it through
    unmodified matches the generic implementation and the autograd reference;
    re-inverting it (rsqrt(save_var + eps)) corrupts every channel whose
    variance deviates from 1.
    """
    logger.debug("GEMS_KUNLUNXIN CUDNN_BATCH_NORM_BACKWARD")
    if save_mean is None or save_var is None:
        raise ValueError(
            "cudnn_batch_norm_backward requires saved training mean and variance"
        )
    if weight is None:
        raise ValueError("cudnn_batch_norm_backward requires an affine weight tensor")

    return batch_norm_backward(
        grad_output,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_var,
        train=True,
        eps=epsilon,
        output_mask=(True, True, True),
    )
