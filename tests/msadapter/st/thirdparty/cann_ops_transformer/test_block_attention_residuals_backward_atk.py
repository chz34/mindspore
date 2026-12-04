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
"""Paired real torch_npu vs MSAdapter acceptance for BlockAttentionResidualsGrad."""
from pathlib import Path

from common.runner import run_paired


def test_block_attention_residuals_backward_paired(request, record_property):
    """
    Feature: BlockAttentionResidualsGrad paired third-party accuracy on A2.
    Description: Run the fixed case space through the real torch_npu upstream entry and MSAdapter, using the
                 same saved inputs, and compare the four gradients.
    Expectation: All 14 device cases and 4 owned variants meet the paired standard; CPU reference stays diagnostic.
                 Synchronous launch attributes provider tiling errors to the launching case.
    """
    run_paired(request, record_property, Path(__file__).with_name("block_attention_residuals_backward_paired.py"),
               "block_attention_residuals_backward", {"atk": 14, "extra": 4}, launch_blocking=True)
