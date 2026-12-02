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
"""Materialize one archived Xing4 recipe and launch eight MindSpore workers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

BUNDLE = Path(__file__).resolve().parent
MS_BASE = "f2f61d0a7dbc09c68dde8e96cb7aee679492a47e"


def digest(path: Path) -> str:
    """Hash an input without loading a dataset into memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def git(source: Path, *args: str) -> str:
    """Read the selected HP checkout identity."""
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


def idle_devices(snapshot: str, devices: list[str]) -> bool:
    """Require explicit healthy and idle entries for every selected physical NPU."""
    for device in devices:
        idle = f"No running processes found in NPU {device} " in snapshot
        healthy = re.search(r"\|\s*" + re.escape(device) + r"\s*\|\s*Ascend\S*\s*\|\s*OK\s*\|", snapshot)
        if not idle or not healthy:
            return False
    return True


def prepare(args: argparse.Namespace, case: dict) -> tuple[Path, dict, list[str]]:
    """Validate inputs and return an execution plan without allocating a device."""
    devices = args.devices.split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or not all(item.isdigit() for item in devices):
        raise ValueError("Original recipes require eight distinct physical device IDs")
    if not 1 <= args.port <= 65535 or args.steps is not None and args.steps < 1:
        raise ValueError("Invalid port or step count")
    source = Path(args.hp_source).resolve()
    revision = git(source, "rev-parse", "HEAD")
    expected = args.hp_revision or case["source"]
    if revision != expected:
        raise ValueError(f"Expected HP {expected}, got {revision}; explicitly pin a reviewed adaptation commit")
    if git(source, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("HP tracked files must be committed before a baseline run")
    data = Path(args.data_prefix).resolve()
    for extension in (".bin", ".idx"):
        if Path(str(data) + extension).stat().st_size == 0:
            raise ValueError(f"Empty dataset file: {data}{extension}")
    inputs = {str(Path(str(data) + ext)): digest(Path(str(data) + ext)) for ext in (".bin", ".idx")}
    root = Path(args.run_root).resolve()
    output = root / case["output_dir"]
    if not output.resolve().is_relative_to(root):
        raise ValueError("Case output must stay within run-root")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; use a new run-root")
    recipe = BUNDLE / "recipes" / case["yaml"]
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    config["model"]["config_path"] = str(BUNDLE / "model.json")
    if "engram_assets_path" in config["model"]["config"]:
        config["model"]["config"]["engram_assets_path"] = str(BUNDLE / "assets/engram-small.json")
    config["dataset"]["data_path"] = str(data)
    config["dataset"]["data_config"]["data_cache_path"] = str(output / "dataset-cache")
    config["checkpoint"]["checkpoint_dir"] = str(output / "checkpoints")
    restore = args.resume_from or case["restore_from"]
    if restore:
        restore_path = Path(restore)
        if not restore_path.is_absolute():
            restore_path = root / restore_path
        if not (restore_path / ".metadata").is_file():
            raise FileNotFoundError(f"Missing checkpoint metadata: {restore_path}")
        config["checkpoint"]["restore_from"] = str(restore_path.resolve())
        config["checkpoint"]["save_ckpt"] = False
    if args.steps is not None:
        config["training"]["train_iters"] = args.steps
    command = [sys.executable, "-m", "mindspore.parallel.cluster.run", "--worker_num=8",
               "--local_worker_num=8", "--node_rank=0", "--master_addr=127.0.0.1",
               f"--master_port={args.port}", "--join=True", "--cluster_time_out=300",
               f"--log_dir={output / 'logs'}", str(BUNDLE / "train_xing4.py"), str(output / "config.yaml")]
    manifest = {"case": args.case, "source_case": case["source_case"], "recipe": case["yaml"],
                "recipe_sha256": digest(recipe), "model_sha256": digest(BUNDLE / "model.json"),
                "engram_sha256": digest(BUNDLE / "assets/engram-small.json"),
                "hp_original": case["source"], "hp_revision": revision, "hp_source": str(source),
                "mindspore_source_base": MS_BASE, "ms_build_id": args.ms_build_id,
                "data_sha256": inputs, "devices": devices, "command": command,
                "effective_config": config, "checkpoint_schedule": "B5_ONLY_FOR_CONTINUOUS_BASELINE",
                "status": "PREPARED", "numerical_acceptance": "NOT_RUN"}
    return output, manifest, command


def main() -> None:
    """Select a case, save its effective inputs and return the distributed exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="129/adamw-bias-off/fsdp8")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--hp-source")
    parser.add_argument("--hp-revision", help="Explicit reviewed route2 adaptation commit; default: original case SHA")
    parser.add_argument("--data-prefix")
    parser.add_argument("--run-root")
    parser.add_argument("--ms-build-id", help="Installed quick_next build commit plus wheel SHA256")
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--port", type=int, default=8118)
    parser.add_argument("--steps", type=int, help="Short diagnostic run; does not count as full recipe acceptance")
    parser.add_argument("--resume-from", help="Checkpoint directory; otherwise use the original case dependency")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and emit plan without importing MS/HP")
    args = parser.parse_args()
    cases = json.loads((BUNDLE / "cases.json").read_text(encoding="utf-8"))
    if args.list:
        print(json.dumps(cases, indent=2, ensure_ascii=False))
        return
    for field in ("hp_source", "data_prefix", "run_root", "ms_build_id"):
        if not getattr(args, field):
            parser.error(f"--{field.replace('_', '-')} is required")
    if args.case not in cases:
        parser.error("Unknown case; use --list")
    output, manifest, command = prepare(args, cases[args.case])
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if sys.platform != "linux":
        parser.error("Ascend execution requires Linux; use --dry-run for offline validation")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(manifest["effective_config"], sort_keys=False), encoding="utf-8")
    report = output / "manifest.json"
    report.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=args.devices, PYTHONNOUSERSITE="1",
               XING4_HP_SOURCE=manifest["hp_source"], XING4_HP_REVISION=manifest["hp_revision"],
               XING4_OUTPUT=str(output))
    try:
        snapshot = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT)
        (output / "resource-at-launch.log").write_text(snapshot, encoding="utf-8")
        if not idle_devices(snapshot, manifest["devices"]):
            manifest.update(exit_code=75, status="BLOCKED_RESOURCES")
            print("Selected NPUs are not all healthy and idle; no workers launched", file=sys.stderr)
        else:
            result = subprocess.run(command, cwd=Path(args.run_root).resolve(), env=env, check=False)
            manifest.update(exit_code=result.returncode,
                            status="TRAIN_RETURNED" if result.returncode == 0 else "FAILED")
        if manifest["exit_code"] == 0:
            reports = [output / f"worker_{rank}.json" for rank in range(8)]
            completed = all(path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("status")
                            == "TRAIN_RETURNED" for path in reports)
            if not completed:
                manifest.update(exit_code=1, status="INCOMPLETE_WORKER_REPORTS")
    except BaseException:
        manifest["status"] = "LAUNCH_INTERRUPTED"
        raise
    finally:
        report.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    raise SystemExit(manifest["exit_code"])


if __name__ == "__main__":
    main()
