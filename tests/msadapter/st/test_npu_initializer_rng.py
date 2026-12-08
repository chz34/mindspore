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
"""Verify that MSAdapter initializers use the Ascend RNG state APIs."""

import os

import mindspore as ms
import numpy as np
import pytest
from mindspore import msadapter as torch

from tests.mark_utils import arg_mark


@pytest.fixture(name="npu_device", scope="module")
def configure_npu():
    """Select the Ascend device assigned to this test worker."""
    index = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", index)
    return torch.device("npu", index)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("initializer", ["normal_", "uniform_"])
def test_npu_initializer_replays_default_generator(npu_device, initializer):
    """
    Feature: Ascend state replay through torch.nn.init.
    Description: Sample twice, restore the original NPU state and replay.
    Expectation: Sampling advances the NPU state and restoring it reproduces the first output.
    """
    with torch.device("cpu"):
        torch.manual_seed(167)
    tensor = torch.empty((8, 16), device=npu_device)
    sample = getattr(torch.nn.init, initializer)

    state = torch.npu.get_rng_state(npu_device)
    assert sample(tensor) is tensor
    first = tensor.asnumpy().copy()
    assert not np.array_equal(torch.npu.get_rng_state(npu_device).asnumpy(), state.asnumpy())
    sample(tensor)
    assert not np.array_equal(first, tensor.asnumpy())

    torch.npu.set_rng_state(state, npu_device)
    assert sample(tensor) is tensor
    np.testing.assert_array_equal(tensor.asnumpy(), first)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize(
    "initializer",
    ["normal_", "uniform_", "xavier_normal_", "xavier_uniform_", "kaiming_normal_", "kaiming_uniform_"],
)
def test_npu_initializer_replays_explicit_generator(npu_device, initializer):
    """
    Feature: Ascend initializers with an explicit torch.Generator.
    Description: Save and restore that generator around two sampling calls.
    Expectation: Explicit state replays the output and the default NPU state is unchanged.
    """
    tensor = torch.empty((8, 16), device=npu_device)
    generator = torch.Generator(device=npu_device).manual_seed(627)
    sample = getattr(torch.nn.init, initializer)

    default_state = torch.npu.get_rng_state(npu_device).asnumpy().copy()
    state = generator.get_state()
    sample(tensor, generator=generator)
    first = tensor.asnumpy().copy()
    assert not np.array_equal(generator.get_state().asnumpy(), state.asnumpy())
    sample(tensor, generator=generator)
    assert not np.array_equal(first, tensor.asnumpy())

    generator.set_state(state)
    assert sample(tensor, generator=generator) is tensor
    np.testing.assert_array_equal(tensor.asnumpy(), first)
    np.testing.assert_array_equal(torch.npu.get_rng_state(npu_device).asnumpy(), default_state)
