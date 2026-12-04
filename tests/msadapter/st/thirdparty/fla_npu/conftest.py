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
"""DUT binding and runtime provenance for the fla_npu suites.

The mechanics are shared with ``common/dut_runtime.py``; this file only wires the
package name, so one conftest can serve every fla_npu operator in the batch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import dut_runtime  # pylint: disable=wrong-import-position

collect_ignore = ["upstream"]

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


def pytest_addoption(parser):
    dut_runtime.add_options(parser, "fla_npu")


def pytest_configure(config):
    dut_runtime.bind_paths(config, "fla_npu")
    dut_runtime.activate(config, "fla_npu")


def pytest_sessionfinish(session, exitstatus):
    dut_runtime.write_report(session, "fla_npu", exitstatus)
