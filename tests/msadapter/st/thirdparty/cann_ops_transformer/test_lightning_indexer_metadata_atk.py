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
"""Paired acceptance: real torch_npu against MSAdapter on the pinned matrix.

The upstream repository ships no ATK JSON for this metadata operator; its fixed
coverage is the ordinary pytest META_* matrix. That matrix is the fixed case
source, and the primary standard is the real upstream torch_npu output on the
same saved descriptors. Metadata is int32 scheduling data, so the comparison is
integer exact (rtol=0, atol=0), scoped to the prefix the native kernel actually
defines (the LiV2Metadata struct for the selected component ABI); the tail bytes
are never written by the kernel and vary call to call even on real torch_npu.
No CPU golden is computed or consulted.
"""

from pathlib import Path

from common.runner import run_paired


def test_lightning_indexer_metadata_atk(request, record_property):
    """
    Feature: Paired metadata acceptance on A2/A5.
    Description: Run all 22 pinned upstream combinations through real torch_npu and MSAdapter on the same inputs.
    Expectation: The kernel-defined int32 prefix is bit-identical between the two
        ends; the provider-defined reserved tail is not compared.
    """
    run_paired(request, record_property, Path(__file__).with_name("metadata_paired.py"),
               "lightning_indexer_metadata", {"upstream_metadata": 22})
