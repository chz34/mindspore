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
"""CANN transformer compatibility package."""

from .ops.attention_residuals import block_attention_residuals
from .ops import block_attention_residuals_backward, block_attention_residuals_grad
from .ops.lightning_indexer import lightning_indexer
from .ops.attention.lightning_indexer_v2.lightning_indexer_metadata import lightning_indexer_metadata
from .ops.sparse_flash_attention_grad import sparse_flash_attention_grad
from .ops import mhc_pre_sinkhorn
from .ops.mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward
from .ops import mhc_post
from .ops import mhc_post_backward

__all__ = ["block_attention_residuals", "block_attention_residuals_backward", "block_attention_residuals_grad", "lightning_indexer", "lightning_indexer_metadata", "sparse_flash_attention_grad", "mhc_pre_sinkhorn", "mhc_pre_sinkhorn_backward", "mhc_post", "mhc_post_backward"]
