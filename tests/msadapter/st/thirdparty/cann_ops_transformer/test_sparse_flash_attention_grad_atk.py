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
"""Paired SparseFlashAttentionGrad acceptance against the real torch_npu entry."""
from pathlib import Path

from common.runner import run_paired

# Same fixed cases as sfa_grad_paired.CASES; the runner re-checks the manifest.
GROUPS = {"bsnd_no_sink": 4, "bsnd_kv_merge": 2, "tnd_rope": 2}


def test_sparse_flash_attention_grad_atk(request, record_property):
    """
    Feature: SparseFlashAttentionGrad paired third-party accuracy on A2.
    Description: Run the fixed case set through real cann_ops_transformer + torch_npu and MSAdapter
        on the same saved inputs.
    Expectation: All 8 paired outputs meet the per-dtype allclose standard against the
        real torch_npu output (rtol from the ATK single_bm epsilon, atol from the
        measured kernel noise floor).
    """
    run_paired(request, record_property, Path(__file__).with_name("sfa_grad_paired.py"),
               "sparse_flash_attention_grad", GROUPS)
