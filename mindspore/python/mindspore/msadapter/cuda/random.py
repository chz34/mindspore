from typing import Union

import msadapter
from msadapter import Tensor
from msadapter._device import _device_target_and_index


def _resolve_device_index(device: Union[int, str, msadapter.device, None] = "npu") -> int:
    """Resolve an NPU/CUDA/Ascend device descriptor to a non-negative device index."""
    if device is None:
        device = "npu"
    target, index = _device_target_and_index(device)
    if target != "Ascend":
        raise ValueError(f"Expected a cuda or npu device, but got {device}")
    return index


def get_rng_state(device: Union[int, str, msadapter.device, None] = "npu") -> Tensor:
    r"""Return the random number generator state of the specified NPU/CUDA device.

    Args:
        device (msadapter.device, str, int, or None, optional): The device to return the RNG state of.
            Default: ``'npu'`` (i.e., ``msadapter.device('npu')``, the current Ascend device).
    """
    from . import _lazy_init, default_generators
    _lazy_init()
    idx = _resolve_device_index(device)
    return default_generators[idx].get_state()


def set_rng_state(state: Tensor, device: Union[int, str, msadapter.device, None] = "npu") -> None:
    r"""Set the random number generator state of the specified NPU/CUDA device.

    Args:
        state (Tensor): The desired RNG state.
        device (msadapter.device, str, int, or None, optional): The device to set the RNG state of.
            Default: ``'npu'`` (i.e., ``msadapter.device('npu')``, the current Ascend device).
    """
    from . import _lazy_init, default_generators
    _lazy_init()
    idx = _resolve_device_index(device)
    default_generators[idx].set_state(state)
