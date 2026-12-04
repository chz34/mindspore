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
"""Chip contracts use the current real device, never an asset or wheel name."""
import ctypes
from importlib import metadata


def is_ascend950():
    """Query after the test has selected its logical Ascend device."""
    library = ctypes.CDLL("libascendcl.so")
    query = library.aclrtGetSocName
    query.argtypes = []
    query.restype = ctypes.c_char_p
    name = query()
    if not name:
        raise RuntimeError("Cannot determine the current Ascend SoC for this contract test")
    return "ascend950" in name.decode().lower()


def is_fla_a5_2610():
    """The fixed released A5 26.10.0 OPP declares narrower kernel branches.

    Do not apply its restrictions to a different/newer provider merely because
    the device is A5: those releases must exercise the full declared matrix.
    """
    return is_ascend950() and metadata.version("flash-linear-attention-npu-a5") == "26.10.0"
