# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""All pinned MhcPreSinkhorn cases against the real upstream torch_npu path."""
from pathlib import Path

from common.runner import run_paired


def test_mhc_pre_sinkhorn_atk(request, record_property):
    """
    Feature: MhcPreSinkhorn paired ATK acceptance on A2.
    Description: Run every fixed ACLNN ST row through real cann_ops_transformer torch_npu and
        MSAdapter on the same saved inputs, comparing hin against the x-dtype tolerance and
        hPost/hRes against the frozen 1e-4 float32 tolerance.
    Expectation: All 100 paired outputs (50 rows x hin + float32 pair) meet the original standard.
    """
    run_paired(request, record_property, Path(__file__).with_name("mhc_pre_sinkhorn_paired.py"),
               "mhc_pre_sinkhorn", {"atk_hin": 50, "atk_f32": 50})
