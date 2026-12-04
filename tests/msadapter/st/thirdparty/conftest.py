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
"""Options and safe local imports for third-party acceptance tests."""

import sys
from pathlib import Path

# pytest may prepend only the selected library directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    """Keep source and installed-wheel invocations explicit on both chip types."""
    group = parser.getgroup("msadapter third-party acceptance")
    group.addoption("--reference-python",
                    help="Python with real CPU PyTorch and pinned ATK for generation/comparison")
    group.addoption("--thirdparty-output",
                    help="Optional artifact parent; defaults to a new system temporary directory")
    group.addoption("--thirdparty-chip", choices=("A2", "A5"), help="Target hardware (recorded, never filters cases)")

    group.addoption("--torch-npu-python",
                    help="Python with real torch_npu, ATK and upstream third-party packages")
    group.addoption("--thirdparty-upstream-module", "--cann-ops-nn-upstream-module",
                    dest="thirdparty_upstream_module", default="",
                    help="Optional upstream package override for vendor-named distributions")
    group.addoption("--msadapter-path", help="Optional source/SDK development path containing msadapter")
    group.addoption("--msadapter-mindspore-path",
                    help="Optional development MindSpore package overlay directory")
