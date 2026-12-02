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
"""Create deterministic functional-test records in HP's MMIDIDX v1 format."""

import argparse
from array import array
import hashlib
import json
from pathlib import Path
import struct
import sys


def generate(prefix: Path, records: int, sequence_length: int, seed: int) -> dict:
    """Write S+1 tokens per document, compatible with Xing41MFRecordDataset.

    This synthetic corpus tests execution, not language-model quality or parity
    with the archived route1 dataset. Format: HP data/tools/io.py, ff1a4ab0.
    """
    if records < 1 or sequence_length < 1 or sys.byteorder != "little":
        raise ValueError("Positive record/sequence counts and a little-endian host are required")
    paths = {suffix: Path(str(prefix) + suffix) for suffix in (".bin", ".idx", ".json")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Dataset output exists; choose a new prefix")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    width = sequence_length + 1
    with paths[".bin"].open("xb") as stream:
        for record in range(records):
            tokens = array("i", ((seed + record * 104729 + position * 8191) % 131068 + 4
                                 for position in range(width)))
            tokens[-1] = 2
            if tokens.itemsize != 4:
                raise RuntimeError("Expected four-byte int32 tokens")
            tokens.tofile(stream)
    with paths[".idx"].open("xb") as stream:
        stream.write(b"MMIDIDX\x00\x00")
        stream.write(struct.pack("<QBQQ", 1, 4, records, records + 1))
        stream.write(struct.pack(f"<{records}i", *([width] * records)))
        stream.write(struct.pack(f"<{records}q", *(index * width * 4 for index in range(records))))
        stream.write(struct.pack(f"<{records + 1}q", *range(records + 1)))
    report = {"purpose": "synthetic_functional_test_only", "records": records,
              "sequence_length": sequence_length, "tokens_per_record": width, "vocab_size": 131072,
              "pad_id": 3, "eod_id": 2, "seed": seed, "generator": "affine_tokens_v1",
              "sha256": {suffix: hashlib.sha256(paths[suffix].read_bytes()).hexdigest()
                         for suffix in (".bin", ".idx")}}
    paths[".json"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Generate a portable corpus large enough for the 150-step recipes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--records", type=int, default=2048)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_prefix, args.records, args.sequence_length, args.seed), indent=2))


if __name__ == "__main__":
    main()
