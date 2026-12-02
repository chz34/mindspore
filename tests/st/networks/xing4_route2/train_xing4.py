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
"""Bootstrap the integrated Adapter before importing the original HP Trainer."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


class B5Checkpoint:
    """Delegate native checkpoint work while retaining the reference B5 anchor."""

    def __init__(self, callback):
        self.callback = callback

    def __getattr__(self, name):
        return getattr(self.callback, name)

    def on_step_end(self, state, **kwargs) -> None:
        """Save only after the fifth real optimizer update."""
        if state.global_step == 5:
            self.callback.on_step_end(state, **kwargs)

    def on_train_end(self, state, **kwargs) -> None:
        """Wait for native saves without replacing B5 with the final step."""
        self.callback.wait_for_pending_save()


def install_anchor(trainer, checkpoint_type) -> None:
    """Preserve the original release's single-anchor checkpoint schedule."""
    config = trainer.config.checkpoint
    if not config.save_ckpt:
        return
    if (config.restore_from is not None or config.save_steps != 5 or config.save_epochs != 0
            or config.save_time_interval_minutes != 0 or config.save_hf_weights or config.is_async):
        raise ValueError("B5 baseline requires the original synchronous checkpoint configuration")
    # The pinned HP release has no public callback replacement API; its observer uses this same list.
    callbacks = trainer._callbacks  # pylint: disable=protected-access
    indices = [index for index, callback in enumerate(callbacks) if isinstance(callback, checkpoint_type)]
    if len(indices) != 1:
        raise RuntimeError("Expected exactly one native checkpoint callback")
    index = indices[0]
    callbacks[index] = B5Checkpoint(callbacks[index])


def main() -> None:
    """Run one msrun worker and preserve the first failing integration stage."""
    rank = os.environ.get("RANK_ID", "0")
    report_path = Path(os.environ["XING4_OUTPUT"]) / f"worker_{rank}.json"
    report = {"rank": rank, "status": "RUNNING", "stage": "adapter_import"}
    try:
        # Optional runtime dependencies are loaded in order to diagnose import failures.
        ms = importlib.import_module("mindspore")
        adapter = importlib.import_module("mindspore.msadapter")
        torch = importlib.import_module("torch")
        root = Path(ms.__file__).resolve().parent
        if not Path(adapter.__file__).resolve().is_relative_to(root):
            raise RuntimeError("MSAdapter must come from the installed MindSpore package")
        if torch.Tensor is not adapter.Tensor:
            raise RuntimeError("torch.Tensor is not the integrated MSAdapter Tensor")
        os.environ["LOCAL_RANK"] = os.environ["DEVICE_ID"]
        ms.set_context(device_target="Ascend", device_id=int(os.environ["DEVICE_ID"]))
        report.update(mindspore=str(ms.__file__), ms_version=ms.__version__,
                      adapter=str(adapter.__file__), torch=str(torch.__file__))
        report["stage"] = "hp_import"
        hp = importlib.import_module("hyper_parallel")
        hp_root = Path(hp.__file__).resolve().parents[1]
        if hp_root != Path(os.environ["XING4_HP_SOURCE"]).resolve():
            raise RuntimeError(f"Editable HP import points to another checkout: {hp_root}")
        revision = subprocess.check_output(["git", "-C", str(hp_root), "rev-parse", "HEAD"], text=True).strip()
        if revision != os.environ["XING4_HP_REVISION"]:
            raise RuntimeError("HP revision changed after launcher validation")
        report.update(hyper_parallel=str(hp.__file__), hp_revision=revision)
        report["stage"] = "config"
        parser = importlib.import_module("hyper_parallel.trainer.config.parser")
        trainer_module = importlib.import_module("hyper_parallel.trainer.text_trainer")
        config = parser.parse_training_args(sys.argv[1:])
        report["stage"] = "trainer_construct"
        trainer = trainer_module.TextTrainer(config)
        report["stage"] = "checkpoint_schedule"
        checkpoint_module = importlib.import_module("hyper_parallel.trainer.callbacks.checkpoint_callback")
        install_anchor(trainer.base, checkpoint_module.CheckpointerCallback)
        report["stage"] = "train"
        trainer.train()
        report.update(status="TRAIN_RETURNED", stage="finished", numerical_acceptance="NOT_RUN")
    except BaseException:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
