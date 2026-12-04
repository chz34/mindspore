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
"""Load the shared, prebuilt MSAdapter third-party bindings on first use."""

from functools import lru_cache
from importlib import import_module


@lru_cache(maxsize=1)
def load_extension():
    """Initialize MindSpore before loading this package's native bindings."""
    import_module("mindspore")
    module_name = f"{__package__}._ms_ops"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ImportError(
            "MSAdapter third-party operators require the prebuilt mindspore.msa_thirdparty._ms_ops "
            "extension from an Ascend MindSpore wheel. "
            "For source development, build the msa_thirdparty CMake target and install/package it "
            "with MindSpore before running operators."
        ) from exc
