# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""One-case device probe; diagnostic only, never an acceptance pass."""
import os
import sys

import numpy as np


def main():
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import mhc_post_backward

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    tokens, n, dim = 8, 4, 128
    grad_output = torch.randn((tokens, n, dim), dtype=torch.float16)
    x = torch.randn((tokens, n, dim), dtype=torch.float16)
    h_res = torch.randn((tokens, n, n), dtype=torch.float32)
    h_out = torch.randn((tokens, dim), dtype=torch.float16)
    h_post = torch.randn((tokens, n), dtype=torch.float32)
    result = mhc_post_backward(grad_output, x, h_res, h_out, h_post)
    print("outputs", len(result))
    for index, value in enumerate(result):
        array = value.astype(ms.float32).asnumpy()
        print(index, tuple(value.shape), value.dtype, bool(np.isfinite(array).all()))
    print("python", sys.executable, "device", os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unset"))


if __name__ == "__main__":
    main()
