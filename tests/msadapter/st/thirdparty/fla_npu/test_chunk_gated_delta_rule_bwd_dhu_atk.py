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
"""All 200 vendored BwdDhu ATK cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_gated_delta_rule_bwd_dhu_atk(request, record_property):
    """
    Feature: BwdDhu paired ATK acceptance on A2/A5.
    Description: Run all 200 pinned cases through real upstream torch_npu and MSAdapter on the same inputs.
    Expectation: All outputs satisfy the original mixed_tolerance_bm comparison parameters.
    """
    run_paired(request, record_property, Path(__file__).with_name("chunk_gated_delta_rule_bwd_dhu_paired.py"),
               "chunk_gated_delta_rule_bwd_dhu", {"atk": 200})
