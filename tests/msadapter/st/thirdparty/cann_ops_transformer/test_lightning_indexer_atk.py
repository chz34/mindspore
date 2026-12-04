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
"""LightningIndexer paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_lightning_indexer_atk(request, record_property):
    """
    Feature: LightningIndexer paired third-party acceptance on A2/A5.
    Description: Run the fixed upstream-derived cases through real torch_npu and MSAdapter
        on the same saved inputs, then compare int32 indices and float32 values exactly.
    Expectation: All 6 declared cases pass, retaining the chip-specific metadata-absence contract;
        the CPU golden is diagnostic only.
    """
    run_paired(request, record_property, Path(__file__).with_name("lightning_indexer_paired.py"),
               "lightning_indexer", {"atk": 6})
