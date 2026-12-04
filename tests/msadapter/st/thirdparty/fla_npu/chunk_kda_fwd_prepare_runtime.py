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
"""Operator-local pytest plugin binding the DUT and recording its real runtime.

Loaded with ``-p chunk_kda_fwd_prepare_runtime`` so the shared third-party
conftest keeps owning the generic options and no per-library conftest is added.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

DEVICE_ID = "DEVICE_ID"
DEVICE_PROOF = {"verified": 0}


def pytest_addoption(parser):
    """Add only the report option; the generic adapter options come from the shared conftest."""
    group = parser.getgroup("chunk_kda_fwd_prepare DUT runtime")
    group.addoption("--runtime-report", help="Path for the actual DUT runtime provenance")


def pytest_configure(config):
    """Bind the worktree adapter, the msa_thirdparty overlay and the installed SDK."""
    adapter = config.getoption("--msadapter-path")
    overlay = config.getoption("--msadapter-mindspore-path")
    if not adapter or not overlay:
        raise ValueError("Prepare checks need --msadapter-path and --msadapter-mindspore-path")
    import mindspore as ms

    # Only msa_thirdparty comes from the overlay; the core stays the installed SDK.
    ms.__path__.insert(0, str(Path(overlay).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(adapter).resolve()))
    import msadapter as torch  # noqa: F401  pylint: disable=unused-import

    package = Path(torch.__file__).resolve().parent.parent / "msa_thirdparty"
    if not (package / "fla_npu").is_dir():
        raise ValueError(f"Adapter alias does not resolve to the operator worktree: {package}")
    sys.path.insert(0, str(package))
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get(DEVICE_ID, "0")))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(result, tensor_type):
    """Accept one returned structure only after it lives on the allocated npu device."""
    from common.artifacts import check_output_devices

    check_output_devices(result, tensor_type, int(os.environ.get(DEVICE_ID, "0")))
    DEVICE_PROOF["verified"] += 1


def pytest_sessionfinish(session, exitstatus):
    """Record the actual bound API source, extension, SDK and device."""
    report = session.config.getoption("--runtime-report")
    if not report or exitstatus != 0:
        return
    if DEVICE_PROOF["verified"] <= 0:
        raise AssertionError("No check verified real npu device output before reporting")
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare

    api = Path(chunk_kda_fwd_prepare.__code__.co_filename).resolve()
    extension = Path(load_extension().__file__).resolve()
    Path(report).write_text(json.dumps({
        "api": str(api), "api_sha256": digest(api),
        "extension": str(extension), "extension_sha256": digest(extension),
        "mindspore": str(Path(ms.__file__).resolve()), "version": ms.__version__,
        "device": int(os.environ.get(DEVICE_ID, "0")), "device_type": "npu",
        "device_checks": DEVICE_PROOF["verified"],
        "device_check": "common.artifacts.check_output_devices accepted each returned tensor on npu:0",
    }, indent=2) + "\n", encoding="utf-8")
