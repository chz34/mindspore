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
"""All pinned bwd-finalize ATK cases plus MS-owned extras against real torch_npu."""
from pathlib import Path

from common.runner import run_paired


def test_chunk_kda_bwd_finalize_atk(request, record_property):
    """
    Feature: bwd-finalize paired ATK acceptance on A2/A5.
    Description: Run the single pinned upstream case and the 40 MS-owned extras through real torch_npu and MSAdapter on identical saved inputs.
    Expectation: Every output satisfies the original mixed_tolerance_bm comparison parameters.
    """
    run_paired(request, record_property, Path(__file__).with_name("chunk_kda_bwd_finalize_paired.py"),
               "chunk_kda_bwd_finalize", {"atk": 1, "extra": 40})
