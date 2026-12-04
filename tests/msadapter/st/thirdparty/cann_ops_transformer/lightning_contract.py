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
"""Independent released-wrapper oracle and valid companion metadata arguments."""
import ast
from functools import lru_cache
import os
from pathlib import Path

REFERENCE_ROOT_ENV = "CANN_OPS_TRANSFORMER_REFERENCE_ROOT"


def reference_root():
    """Find the package supplied with the selected CANN, without importing torch."""
    explicit = os.environ.get(REFERENCE_ROOT_ENV)
    ascend = os.environ.get("ASCEND_HOME_PATH")
    if not explicit and not ascend:
        raise ValueError("Set ASCEND_HOME_PATH or " + REFERENCE_ROOT_ENV + " for the released reference package")
    root = Path(explicit).expanduser().resolve() if explicit else (Path(ascend) / "python/site-packages").resolve()
    if not (root / "cann_ops_transformer").is_dir():
        raise ValueError(f"No released cann_ops_transformer package at {root}")
    return root


@lru_cache(maxsize=1)
def metadata_contract():
    """Read the real upstream allocation constant, independent of the DUT code.

    The frozen 36/72-core struct defines 864 int32 slots in the 1024-slot ABI;
    the 9.3 80/80-core struct defines 1280 slots in the 2048-slot ABI. Reserved
    tails are not output values and must never enter an accuracy denominator.
    """
    path = reference_root() / "cann_ops_transformer/ops/attention/lightning_indexer_v2/lightning_indexer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    declarations = [ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "LI_METADATA_SIZE"
                            for target in node.targets)]
    if len(declarations) != 1 or declarations[0] not in (1024, 2048):
        raise ValueError(f"Unverified LightningIndexer metadata ABI in {path}: {declarations}")
    capacity = declarations[0]
    return capacity, {1024: 864, 2048: 1280}[capacity]


def metadata_arguments(case):
    """Describe the exact saved Q/K layout to the companion pre-operator."""
    if case["layout_q"] == "TND":
        cu_q, cu_k = case["cu_seqlens"]
        batch = len(cu_q) - 1
        query = max(end - begin for begin, end in zip(cu_q, cu_q[1:]))
        key = max(end - begin for begin, end in zip(cu_k, cu_k[1:]))
    else:
        batch, query = case["batch"], case["s1"]
        key = max(case["pa"]["seqused_k"]) if case["layout_k"] == "PA_BBND" else case["s2"]
    return {"num_heads_q": case["n1"], "num_heads_k": case["n2"], "head_dim": 128, "topk": case["topk"],
            "batch_size": batch, "max_seqlen_q": query, "max_seqlen_k": key,
            "layout_q": case["layout_q"], "layout_k": case["layout_k"],
            "mask_mode": case["mask_mode"], "cmp_ratio": case.get("cmp_ratio", 1)}
