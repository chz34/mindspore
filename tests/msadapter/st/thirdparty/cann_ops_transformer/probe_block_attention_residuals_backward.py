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
"""One-case device probe; diagnostic only, never an acceptance pass."""
import os
import sys

import numpy as np


def main():
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import block_attention_residuals_backward

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    token_num, block_num, hidden = 64, 4, 2048
    p = torch.randn((token_num, hidden), dtype=torch.float32)
    r = torch.randn((token_num, block_num, hidden), dtype=torch.float32)
    w = torch.randn((1, hidden), dtype=torch.float32)
    n = torch.randn((hidden,), dtype=torch.float32)
    g = torch.randn((token_num, hidden), dtype=torch.float32)
    inv = torch.rand((token_num, block_num + 1), dtype=torch.float32) + 0.5
    probs = torch.rand((token_num, block_num + 1), dtype=torch.float32)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    result = block_attention_residuals_backward(p, r, w, n, g, inv, probs)
    print("outputs", len(result))
    for index, value in enumerate(result):
        array = value.asnumpy()
        print(index, tuple(value.shape), value.dtype, bool(np.isfinite(array).all()))
    print("python", sys.executable, "device", os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unset"))


if __name__ == "__main__":
    main()
