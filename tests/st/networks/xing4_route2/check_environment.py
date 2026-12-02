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
"""Check ordered runtime imports without constructing a model or running device ops."""

import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import traceback


def main() -> None:
    """Persist each import stage, including the first failing traceback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {"status": "RUNNING", "python": sys.version, "device_execution": "NOT_RUN",
              "packages": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}}
    try:
        for name in ("mindspore", "mindspore.msadapter", "torch", "hyper_parallel",
                     "hyper_parallel.trainer.config.parser", "hyper_parallel.trainer.text_trainer"):
            report["stage"] = name
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            module = importlib.import_module(name)
            report[name] = str(module.__file__)
        ms = sys.modules["mindspore"]
        adapter = sys.modules["mindspore.msadapter"]
        if not Path(adapter.__file__).resolve().is_relative_to(Path(ms.__file__).resolve().parent):
            raise RuntimeError("Adapter must belong to the installed MindSpore package")
        if sys.modules["torch"].Tensor is not adapter.Tensor:
            raise RuntimeError("torch.Tensor is not the integrated Adapter Tensor")
        report["status"] = "IMPORTS_PASSED"
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: {report['stage']}; report={args.output}")
    raise SystemExit(0 if report["status"] == "IMPORTS_PASSED" else 1)


if __name__ == "__main__":
    main()
