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
"""Paired real torch_npu vs MSAdapter acceptance for MhcPost."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_post_paired(request, record_property):
    """
    Feature: MhcPost paired third-party accuracy on A2.
    Description: Run the fixed forward case space through the real torch_npu upstream entry and MSAdapter,
                 using the same saved inputs, and compare the single output.
    Expectation: All 8 device cases and 2 owned non-contiguous variants meet the registered
                 mixed_tolerance_bm standard against the real torch_npu baseline; the CPU reference stays
                 diagnostic.
    """
    run_paired(request, record_property, Path(__file__).with_name("mhc_post_paired.py"),
               "mhc_post", {"atk": 8, "extra": 2})
