"""Unit tests for torch.npu.get_rng_state / set_rng_state device adaptation."""

from unittest.mock import patch

import mindspore as ms
import pytest

import msadapter as torch


class _FakeHandle:
    def __init__(self, device, device_id, initial_state):
        self.device = device
        self.device_id = device_id
        self.state = initial_state

    def get_state(self):
        return self.state

    def set_state(self, state):
        self.state = state


class _FakeGenerator:
    def __init__(self, handle):
        self._handle = handle

    def get_state(self):
        return self._handle.get_state()

    def set_state(self, state):
        self._handle.set_state(state)


class _FakeDefaultGenerators:
    def __init__(self):
        self.handles = {}

    def __getitem__(self, idx):
        if idx not in self.handles:
            self.handles[idx] = _FakeHandle("Ascend", idx, f"init-state-{idx}")
        return _FakeGenerator(self.handles[idx])


def test_npu_rng_state_exports_adapter_functions():
    """
    Feature: NPU RNG state exports.
    Description: Check that torch.npu and torch.cuda export adapter RNG state functions.
    Expectation: They reference msadapter.cuda.random functions rather than MindSpore no-device wrappers.
    """
    from msadapter.cuda import random as cuda_random

    assert torch.npu.get_rng_state is cuda_random.get_rng_state
    assert torch.npu.set_rng_state is cuda_random.set_rng_state
    assert torch.cuda.get_rng_state is cuda_random.get_rng_state
    assert torch.cuda.set_rng_state is cuda_random.set_rng_state


@pytest.mark.parametrize("device_arg,current,expected_idx", [
    (None, ("Ascend", 3), 3),
    (None, ("CPU", 2), 0),
    ("npu", ("Ascend", 3), 3),
    ("npu", ("CPU", 2), 0),
    ("cuda", ("Ascend", 4), 4),
    ("Ascend", ("Ascend", 2), 2),
    (0, ("Ascend", 3), 0),
    (5, ("Ascend", 3), 5),
    ("npu:1", ("Ascend", 3), 1),
    ("cuda:2", ("Ascend", 3), 2),
    ("Ascend:4", ("Ascend", 3), 4),
    (torch.device("npu"), ("Ascend", 3), 3),
    (torch.device("npu:2"), ("Ascend", 3), 2),
    (torch.device("cuda:1"), ("Ascend", 3), 1),
    (torch.device(4), ("Ascend", 3), 4),
])
def test_npu_rng_state_device_resolution_and_call_forms(device_arg, current, expected_idx):
    """
    Feature: NPU RNG state device argument compatibility.
    Description: Call get_rng_state and set_rng_state with positional/keyword/omitted device and state= forms.
    Expectation: Calls resolve to the expected per-device generator and update only that device.
    """
    fake_gens = _FakeDefaultGenerators()
    current_info = ms.device_manager.DeviceInfo(*current)
    with (
        patch.object(ms, "get_current_device", return_value=current_info),
        patch.object(torch.npu, "default_generators", fake_gens),
    ):
        if device_arg is None:
            assert torch.npu.get_rng_state() == f"init-state-{expected_idx}"
            assert torch.npu.get_rng_state(None) == f"init-state-{expected_idx}"
            torch.npu.set_rng_state("state-pos")
            assert fake_gens.handles[expected_idx].state == "state-pos"
            torch.npu.set_rng_state(state="state-kw")
            assert fake_gens.handles[expected_idx].state == "state-kw"
            torch.npu.set_rng_state(state="state-none", device=None)
            assert fake_gens.handles[expected_idx].state == "state-none"
        else:
            assert torch.npu.get_rng_state(device_arg) == f"init-state-{expected_idx}"
            assert torch.npu.get_rng_state(device=device_arg) == f"init-state-{expected_idx}"
            torch.npu.set_rng_state("state-pos", device_arg)
            assert fake_gens.handles[expected_idx].state == "state-pos"
            torch.npu.set_rng_state("state-kw-dev", device=device_arg)
            assert fake_gens.handles[expected_idx].state == "state-kw-dev"
            torch.npu.set_rng_state(state="state-kw-both", device=device_arg)
            assert fake_gens.handles[expected_idx].state == "state-kw-both"


def test_npu_rng_state_per_device_isolation():
    """
    Feature: Per-device Ascend RNG isolation.
    Description: Mutate and restore RNG state on device 0 and device 1 independently.
    Expectation: Changing device 0 state never affects device 1 state and vice versa.
    """
    fake_gens = _FakeDefaultGenerators()
    with patch.object(torch.npu, "default_generators", fake_gens):
        s0 = torch.npu.get_rng_state(0)
        s1 = torch.npu.get_rng_state(1)
        assert s0 == "init-state-0"
        assert s1 == "init-state-1"

        torch.npu.set_rng_state("dev0-updated", 0)
        assert torch.npu.get_rng_state("npu:0") == "dev0-updated"
        assert torch.npu.get_rng_state("npu:1") == "init-state-1"

        torch.npu.set_rng_state(state="dev1-updated", device=torch.device("npu:1"))
        assert torch.npu.get_rng_state(0) == "dev0-updated"
        assert torch.npu.get_rng_state(1) == "dev1-updated"

        torch.npu.set_rng_state(s0, 0)
        assert torch.npu.get_rng_state(0) == "init-state-0"
        assert torch.npu.get_rng_state(1) == "dev1-updated"


@pytest.mark.parametrize("bad_device,exc_type", [
    ("cpu", ValueError),
    ("cpu:0", ValueError),
    ("meta", ValueError),
    (torch.device("cpu"), ValueError),
    (-1, ValueError),
    ("npu:-1", ValueError),
    (torch.device("npu", -1), ValueError),
    (True, TypeError),
    (False, TypeError),
    (1.5, TypeError),
])
def test_npu_rng_state_rejects_invalid_device(bad_device, exc_type):
    """
    Feature: NPU RNG state device validation.
    Description: Pass non-Ascend, negative, or non-device descriptors.
    Expectation: Raise ValueError or TypeError instead of silently ignoring device.
    """
    with pytest.raises(exc_type):
        torch.npu.get_rng_state(bad_device)
    with pytest.raises(exc_type):
        torch.npu.set_rng_state("dummy", bad_device)


@pytest.mark.parametrize("count,out_of_range_device", [
    (2, 2),
    (2, "npu:2"),
    (2, torch.device("npu:3")),
    (0, 0),
])
def test_npu_rng_state_rejects_out_of_range_device(count, out_of_range_device):
    """
    Feature: Out-of-range NPU device index validation.
    Description: Request RNG state or default generator for an index >= device_count().
    Expectation: Raise RuntimeError before calling _get_default_generator.
    """
    called = []

    def fail_if_called(target, idx):
        called.append((target, idx))
        raise AssertionError("_get_default_generator must not be called for out-of-range index")

    with (
        patch.object(torch.npu, "device_count", return_value=count),
        patch.object(ms._c_expression, "_get_default_generator", fail_if_called, create=True),
    ):
        with pytest.raises(RuntimeError, match="Invalid NPU device index"):
            torch.npu.get_rng_state(out_of_range_device)
        with pytest.raises(RuntimeError, match="Invalid NPU device index"):
            torch.npu.set_rng_state("dummy", out_of_range_device)
        if isinstance(out_of_range_device, int):
            with pytest.raises(RuntimeError, match="Invalid NPU device index"):
                _ = torch.npu.default_generators[out_of_range_device]
    assert not called


def test_default_generators_binds_per_device_core_handle():
    """
    Feature: DefaultGenerators backend binding.
    Description: Index default_generators[0] and default_generators[1] with mocked _get_default_generator.
    Expectation: Each index queries _get_default_generator("Ascend", idx) and preserves distinct handles.
    """
    handles = {}

    def fake_get_default_generator(target, idx):
        key = (target, idx)
        if key not in handles:
            handles[key] = _FakeHandle(target, idx, f"core-{target}-{idx}")
        return handles[key]

    with (
        patch.object(torch.npu, "device_count", return_value=2),
        patch.object(ms._c_expression, "_get_default_generator", fake_get_default_generator, create=True),
    ):
        g0 = torch.npu.default_generators[0]
        g1 = torch.npu.default_generators[1]
        assert isinstance(g0, ms.Generator)
        assert isinstance(g1, ms.Generator)
        assert g0._handle is handles[("Ascend", 0)]  # pylint: disable=protected-access
        assert g1._handle is handles[("Ascend", 1)]  # pylint: disable=protected-access
        assert g0._handle is not g1._handle  # pylint: disable=protected-access

    with pytest.raises(TypeError):
        _ = torch.npu.default_generators[True]
    with pytest.raises(ValueError):
        _ = torch.npu.default_generators[-1]


def test_default_generators_raises_when_core_api_missing():
    """
    Feature: Explicit failure when core lacks per-device generator API.
    Description: Remove _get_default_generator from mindspore._c_expression and index default_generators[0].
    Expectation: Raise RuntimeError rather than silently falling back to a device-ignoring default generator.
    """
    had_attr = hasattr(ms._c_expression, "_get_default_generator")
    original = getattr(ms._c_expression, "_get_default_generator", None)
    try:
        if had_attr:
            delattr(ms._c_expression, "_get_default_generator")
        with patch.object(torch.npu, "device_count", return_value=1):
            with pytest.raises(RuntimeError, match="_get_default_generator"):
                _ = torch.npu.default_generators[0]
    finally:
        if had_attr:
            setattr(ms._c_expression, "_get_default_generator", original)


def test_fork_rng_uses_per_device_npu_rng_state():
    """
    Feature: torch.random.fork_rng integration with torch.npu RNG state.
    Description: Enter fork_rng(devices=[0, 1], device_type="npu"), mutate states, and exit.
    Expectation: Both devices are saved and restored independently without TypeError.
    """
    fake_gens = _FakeDefaultGenerators()
    cpu_state = {"val": "cpu-init"}
    with (
        patch.object(torch.npu, "default_generators", fake_gens),
        patch.object(torch, "get_rng_state", side_effect=lambda: cpu_state["val"]),
        patch.object(torch, "set_rng_state", side_effect=lambda s: cpu_state.__setitem__("val", s)),
    ):
        with torch.random.fork_rng(devices=[0, 1], device_type="npu"):
            torch.npu.set_rng_state("mut-0", 0)
            torch.npu.set_rng_state("mut-1", 1)
            assert torch.npu.get_rng_state(0) == "mut-0"
            assert torch.npu.get_rng_state(1) == "mut-1"
        assert torch.npu.get_rng_state(0) == "init-state-0"
        assert torch.npu.get_rng_state(1) == "init-state-1"
