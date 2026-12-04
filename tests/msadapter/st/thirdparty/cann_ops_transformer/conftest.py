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
"""DUT binding and runtime provenance for the cann_ops_transformer suites.

The mechanics are shared with ``common/dut_runtime.py``; this file only wires the
package name. Operators that need provenance write it through the shared helper,
so no single operator is hard-coded in a conftest that serves nine of them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import dut_runtime  # pylint: disable=wrong-import-position

collect_ignore = ["upstream"]

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


def pytest_addoption(parser):
    dut_runtime.add_options(parser, "cann_ops_transformer")


def pytest_configure(config):
    dut_runtime.bind_paths(config, "cann_ops_transformer")
    dut_runtime.activate(config, "cann_ops_transformer")


def pytest_sessionfinish(session, exitstatus):
    dut_runtime.write_report(session, "cann_ops_transformer", exitstatus)


def bind_mindspore_overlay(config, mindspore):
    """Expose the built ``msa_thirdparty`` overlay through the SDK package path."""
    return dut_runtime.bind_mindspore_overlay(config, mindspore)
