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
"""Masked Adam updates for real sparse COO gradients."""
import copy
import math

from mindspore import context, mint
from mindspore.common import dtype as mstype
from mindspore.common.api import _pynative_executor
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.common.tensor import Tensor
from mindspore.common._sparse_tensor import COOTensor
from mindspore.experimental.optim.optimizer import Optimizer


def _coalesced_values(gradient):
    """Coalesce coordinates without materializing a dense gradient or dropping stored zeros."""
    indices, values = gradient.indices, gradient.values
    sparse_dims = indices.shape[1]
    keys = (indices[:, 0].astype(mstype.int64) if sparse_dims else
            mint.zeros((indices.shape[0],), dtype=mstype.int64))
    for dim in range(1, sparse_dims):
        keys = keys * gradient.shape[dim] + indices[:, dim]
    unique_keys, inverse = mint.unique(keys, sorted=True, return_inverse=True)
    values = mint.index_add(mint.zeros((unique_keys.shape[0],) + values.shape[1:], dtype=values.dtype),
                            0, inverse, values)
    return unique_keys, values, math.prod(gradient.shape[:sparse_dims])


def _copy_groups(groups):
    """Clone saved Tensor storage once while retaining shared group values."""
    memo = {}
    visited = set()

    def clone_tensors(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, Tensor):
            memo[id(value)] = mint.clone(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                clone_tensors(key)
                clone_tensors(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                clone_tensors(item)

    clone_tensors(groups)
    return copy.deepcopy(groups, memo)


class SparseAdam(Optimizer):
    r"""
    Applies masked Adam updates to dense parameters with sparse COO gradients.

    Only coordinates stored in a gradient update the corresponding parameter and
    moment values. Repeated coordinates are summed before the nonlinear update;
    explicitly stored zeros are retained. The first and second moments are dense.

    Note:
        Only PyNative mode is supported. Call the optimizer with a tuple of real COO
        gradients, in parameter order. A ``None`` gradient skips that parameter and
        its step counter. An empty COO gradient increments the counter without
        changing parameters or moments. ``step(closure=None)`` alternatively reads
        retained parameter gradients. Optimization is not differentiable.

    Args:
        params (Iterable[Parameter], Iterable[tuple[str, Parameter]] or Iterable[dict]):
            Dense real or named parameters, or dictionaries defining parameter groups. Parameters use float16,
            float32, float64 or bfloat16.
        lr (Union[float, Tensor], optional): Positive learning rate. A Tensor must
            contain one element and is retained in the parameter group. Default: ``1e-3``.
        betas (tuple[float, float], optional): Moment decay coefficients in
            :math:`[0, 1)`. Default: ``(0.9, 0.999)``.
        eps (float, optional): Positive denominator stabilizer. Default: ``1e-8``.
        maximize (bool, optional): Whether to maximize the objective. Default: ``False``.

    Inputs:
        - **gradients** (tuple[COOTensor or None]) - Sparse COO gradients matching
          the shape and dtype of the parameters. Coordinates have shape
          :math:`(nnz, sparse\_dim)` and values have shape
          :math:`(nnz, *dense\_shape)`.

    Outputs:
        bool, ``True`` after updating the parameters.

    Raises:
        ValueError: If parameters are empty or complex, hyperparameters are out of range,
            or gradient shape/dtype does not match its parameter.
        TypeError: If an element of `params` is not a Parameter.
        RuntimeError: If a supplied gradient is dense or the execution mode is not PyNative.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from mindspore import mint
        >>> from mindspore.common._sparse_tensor import COOTensor
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> weight = ms.Parameter(ms.Tensor(np.ones((3, 2)), ms.float32))
        >>> optimizer = mint.optim.SparseAdam([weight], lr=0.01)
        >>> gradient = COOTensor(ms.Tensor([[1]], ms.int64),
        ...                      ms.Tensor([[0.5, -0.5]], ms.float32), (3, 2))
        >>> print(optimizer((gradient,)))
        True
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False):
        if isinstance(lr, Tensor) and lr.size != 1:
            raise ValueError("Tensor lr must be 1-element")
        positive_lr = 0.0 < lr
        if not positive_lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        positive_eps = 0.0 < eps
        if not positive_eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        for index, beta in enumerate((betas[0], betas[1])):
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"Invalid beta parameter at index {index}: {beta}")
        # Match the upstream two-coefficient contract, including short sequences.
        _ = betas[0], betas[1]
        if params is None:
            raise TypeError("'NoneType' object is not iterable")
        if isinstance(params, Tensor):
            raise TypeError("params must be an iterable of Parameters or parameter groups")
        super().__init__(params, {'lr': lr, 'betas': betas, 'eps': eps, 'maximize': maximize})

    def add_param_group(self, param_group):
        """Add dense parameters while retaining group hyperparameters and Tensor lr identity."""
        if isinstance(param_group, dict):
            raw_params = param_group['params']
            if isinstance(raw_params, set):
                raise TypeError("Optimizer parameters need to be organized in ordered collections")
            candidates = [raw_params] if isinstance(raw_params, (Parameter, COOTensor)) else list(raw_params)
            parameters, names = [], []
            for parameter in candidates:
                if isinstance(parameter, tuple):
                    names.append(parameter[0])
                    parameter = parameter[1]
                parameters.append(parameter)
            if names:
                if len(names) != len(parameters):
                    raise ValueError("all optimizer params should be with/without names. Some param names are missing")
                param_group['param_names'] = names
            for parameter in parameters:
                if isinstance(parameter, COOTensor):
                    raise ValueError("SparseAdam requires dense parameter tensors")
                if not isinstance(parameter, Parameter):
                    raise TypeError("optimizer can only optimize Tensors (Parameters in MindSpore), "
                                    f"but one of the params is {type(parameter).__name__}")
            param_group['params'] = parameters
        param_group = self._preprocess_param_group(param_group)
        for parameter in param_group['params']:
            if parameter.dtype in (mstype.complex64, mstype.complex128):
                raise ValueError("SparseAdam does not support complex parameters")
        for name, default in self.defaults.items():
            param_group.setdefault(name, default)
        if any(('param_names' in group) != ('param_names' in param_group) for group in self.param_groups):
            raise ValueError("all optimizer param groups should be with/without names")
        self.param_groups.append(param_group)
        self.parameters = ParameterTuple(tuple(self.parameters) + tuple(param_group['params']))
        self.group_start_id.append(len(self.parameters))

    def _update(self, gradients):
        """Collect one complete group before applying the upstream functional updates."""
        if context.get_context('mode') != context.PYNATIVE_MODE:
            raise RuntimeError("SparseAdam supports PyNative mode only")
        if len(gradients) != len(self.parameters):
            raise ValueError("gradients must have one entry per parameter")
        offset = 0
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            maximize = group.get('maximize', False)
            updates = []
            for parameter in group['params']:
                gradient = gradients[offset]
                offset += 1
                if gradient is None:
                    continue
                if not isinstance(gradient, COOTensor):
                    raise RuntimeError("SparseAdam does not support dense gradients, please consider Adam instead")
                if gradient.shape != parameter.shape or gradient.dtype != parameter.dtype:
                    raise ValueError("gradient shape and dtype must match the parameter")
                state = self.state[parameter]
                if not state:
                    state['step'] = 0
                    state['exp_avg'] = Parameter(mint.zeros_like(parameter), requires_grad=False)
                    state['exp_avg_sq'] = Parameter(mint.zeros_like(parameter), requires_grad=False)
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1
                # Duplicate parameters are legal upstream: each occurrence keeps
                # its own step snapshot, while moments share their original buffers.
                updates.append((parameter, gradient, exp_avg, exp_avg_sq, state['step']))
            eps, lr = group['eps'], group['lr']
            if isinstance(lr, Tensor) and lr.ndim:
                lr = mint.squeeze(lr, ())
            for parameter, gradient, exp_avg, exp_avg_sq, step in updates:
                if gradient.values.size == 0:
                    continue
                indices, values, sparse_size = _coalesced_values(gradient)
                if maximize:
                    values = mint.neg(values)
                view_shape = (sparse_size,) + values.shape[1:]
                avg = exp_avg.reshape(view_shape)
                avg_sq = exp_avg_sq.reshape(view_shape)
                old_avg = mint.index_select(avg, 0, indices)
                old_avg_sq = mint.index_select(avg_sq, 0, indices)
                avg_delta = (values - old_avg) * (1 - beta1)
                sq_delta = (values * values - old_avg_sq) * (1 - beta2)
                exp_avg.copy_(mint.index_add(avg, 0, indices, avg_delta).reshape(parameter.shape))
                exp_avg_sq.copy_(mint.index_add(avg_sq, 0, indices, sq_delta).reshape(parameter.shape))
                numerator = old_avg + avg_delta
                denominator = mint.sqrt(old_avg_sq + sq_delta) + eps
                step_size = lr * math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
                delta = -step_size * (numerator / denominator)
                updated = mint.index_add(parameter.reshape(view_shape), 0, indices, delta)
                parameter.copy_(updated.reshape(parameter.shape))
        return True

    def construct(self, gradients):
        """Update from sparse gradients in the native mint optimizer calling convention."""
        previous = _pynative_executor.enable_grad()
        _pynative_executor.set_enable_grad(False)
        try:
            return self._update(gradients)
        finally:
            _pynative_executor.set_enable_grad(previous)

    def step(self, closure=None):
        """Update retained gradients and return the optional reevaluated closure loss."""
        loss = None
        previous = _pynative_executor.enable_grad()
        try:
            if closure is not None:
                _pynative_executor.set_enable_grad(True)
                loss = closure()
            _pynative_executor.set_enable_grad(False)
            # Native tensor gradient storage is exposed through this internal property.
            gradients = tuple(parameter._grad for parameter in self.parameters)  # pylint: disable=protected-access
            self._update(gradients)
        finally:
            _pynative_executor.set_enable_grad(previous)
        return loss

    def zero_grad(self, set_to_none=True):
        """Clear retained gradients; zeroing a sparse gradient removes all stored entries."""
        for parameter in self.parameters:
            gradient = parameter._grad  # pylint: disable=protected-access
            if gradient is None:
                continue
            if set_to_none:
                parameter._grad = None  # pylint: disable=protected-access
            elif isinstance(gradient, COOTensor):
                parameter._grad = COOTensor(gradient.indices[:0], gradient.values[:0],  # pylint: disable=protected-access
                                           gradient.shape)
            else:
                parameter._grad = mint.zeros_like(gradient)  # pylint: disable=protected-access

    def state_dict(self):
        """Return optimizer steps, moments and parameter groups indexed by parameter order."""
        indices = {id(parameter): index for index, parameter in enumerate(self.parameters)}
        groups = [{**{key: value for key, value in group.items() if key != 'params'},
                   'params': [indices[id(parameter)] for parameter in group['params']]}
                  for group in self.param_groups]
        state = {indices[id(parameter)]: value for parameter, value in self.state.items()}
        return {'state': state, 'param_groups': groups}

    def load_state_dict(self, state_dict):
        """Restore optimizer state onto the current parameters in group order."""
        groups = _copy_groups(state_dict['param_groups'])
        if len(groups) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        if any(len(saved['params']) != len(current['params'])
               for saved, current in zip(groups, self.param_groups)):
            raise ValueError("loaded state dict contains a parameter group with a different size")
        mapping = {index: parameter for saved, current in zip(groups, self.param_groups)
                   for index, parameter in zip(saved['params'], current['params'])}
        self.state.clear()
        for index, saved in state_dict['state'].items():
            parameter = mapping[index]
            self.state[parameter] = {
                key: Parameter(value.astype(parameter.dtype).copy(), requires_grad=False)
                if isinstance(value, Tensor) else copy.deepcopy(value) for key, value in saved.items()}
        restored_groups = []
        for saved, current in zip(groups, self.param_groups):
            restored = {key: value for key, value in saved.items() if key != 'params'}
            restored['params'] = current['params']
            if 'param_names' in current and 'param_names' not in restored:
                restored['param_names'] = current['param_names']
            restored_groups.append(restored)
        self.param_groups = restored_groups
