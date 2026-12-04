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
"""Operator-neutral DUT binding and runtime-provenance writing for pytest suites.

Nine operators shared one conftest before this batch, each hard-coding the single
operator it imported at ``pytest_sessionfinish``. Two operators cannot do that at
the same time, so the mechanics live here instead:

* :func:`bind_paths` puts the worktree adapter first on ``sys.path`` so a case
  never silently imports the installed upstream package.
* :func:`activate` exposes the built ``msa_thirdparty`` overlay through the SDK
  and selects the real device, only when a runtime report was requested (an ATK
  orchestrator must stay inert).
* :func:`write_report` records the API file, the extension, the MindSpore build
  and the number of accepted on-device outputs.

The reported API is never guessed from a fixed name table. It is resolved from
``--runtime-report-module`` (first public callable defined in that module), or
from the collected test file stem (``test_<operator>.py`` -> ``<operator>``),
which is the convention every suite in this batch follows.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

collect_ignore = ["upstream"]

# Shared across operators: a session that runs several suites accumulates the
# total the report claims, and each suite adds only the outputs it accepted.
DEVICE_PROOF = {"verified": 0}
def add_options(parser, package):
    """Declare the shared options on one package's conftest."""
    group = parser.getgroup(f"{package} DUT runtime")
    group.addoption("--runtime-report", help="Path for the actual DUT runtime provenance")
    group.addoption("--runtime-report-module",
                    help="Dotted module whose public entry the provenance report names")


def bind_paths(config, package):
    """Put the worktree adapter (and its third-party package) first on sys.path."""
    adapter_path = config.getoption("msadapter_path", default=None)
    mindspore_path = config.getoption("msadapter_mindspore_path", default=None)
    config._msa_overlay = (  # pylint: disable=protected-access
        Path(mindspore_path).expanduser().resolve() if mindspore_path else None)
    if not adapter_path:
        return None
    adapter_root = Path(adapter_path).expanduser().resolve()
    if not (adapter_root / "msadapter").is_dir():
        raise ValueError(f"--msadapter-path does not contain msadapter: {adapter_root}")
    thirdparty_root = (adapter_root / "msadapter").resolve().parent / "msa_thirdparty"
    if not (thirdparty_root / package).is_dir():
        raise ValueError(f"adapter tree has no {package} package: {thirdparty_root}")
    for entry in (thirdparty_root, adapter_root):
        value = str(entry)
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    return adapter_root


def bind_mindspore_overlay(config, mindspore):
    """Expose the built ``msa_thirdparty`` overlay through the SDK package path."""
    overlay = getattr(config, "_msa_overlay", None)
    if overlay is None:
        return None
    if not (overlay / "msa_thirdparty").is_dir():
        raise ValueError(f"--msadapter-mindspore-path has no msa_thirdparty: {overlay}")
    entry = str(overlay)
    if entry not in mindspore.__path__:
        mindspore.__path__.insert(0, entry)
    return overlay


def activate(config, package):
    """Bind the overlay and the device for a real DUT run; inert for an ATK parent."""
    if not config.getoption("--runtime-report"):
        return
    overlay = getattr(config, "_msa_overlay", None)
    if overlay is None:
        raise ValueError("Numerical DUT tests need --msadapter-mindspore-path")
    import mindspore as ms

    bind_mindspore_overlay(config, ms)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))


def _public_callable(module):
    """Return the operator entry the module defines itself, never an import."""
    candidates = [value for name, value in vars(module).items()
                  if callable(value) and not name.startswith("_")
                  and getattr(value, "__module__", "") == module.__name__
                  and getattr(value, "__code__", None) is not None]
    if not candidates:
        return None
    # Prefer the one named after the module's last component, then a public alias.
    last = module.__name__.rsplit(".", 1)[-1]
    for value in candidates:
        if value.__name__ == last:
            return value
    return candidates[0]


def _operator_api_files(session, package, stem):
    """Operator entry files that the collected tests actually imported.

    Inspecting each item module's globals is exact: the callable whose
    ``__module__`` lives in the operator package is the one the test bound, so
    the report names the API that really ran instead of a guessed name table.
    """
    seen = {}
    for item in session.items:
        module = getattr(item, "module", None)
        if module is None:
            continue
        for value in vars(module).values():
            name = getattr(value, "__module__", "") or ""
            if not name.startswith(package + "."):
                continue
            code = getattr(value, "__code__", None)
            if code is None:
                continue
            path = Path(code.co_filename).resolve()
            seen.setdefault(path, name)
    return seen


def resolve_api(session, package, stem):
    """Pick the single operator API file the test run exercised."""
    explicit = session.config.getoption("--runtime-report-module", default=None)
    if explicit:
        module = importlib.import_module(explicit)
        entry = _public_callable(module)
        if entry is None:
            raise ValueError(f"--runtime-report-module {explicit} exposes no operator callable")
        return Path(entry.__code__.co_filename).resolve(), explicit
    candidates = _operator_api_files(session, package, stem)
    matching = {path: name for path, name in candidates.items() if path.stem == stem}
    if len(candidates) != 1:
        if not candidates:
            raise ValueError("No operator entry was imported by the collected tests; "
                             "pass --runtime-report-module with its dotted module name")
        # Several operators ran in one session: the report can name only one API
        # file, and guessing which one is the whole bug this report must avoid.
        raise ValueError("Several operator entries ran in one session (" +
                         ', '.join(sorted(n for n in candidates.values())) +
                         "); run one operator per invocation or pass --runtime-report-module")
    path, name = next(iter(candidates.items()))
    if matching and path.stem != stem:
        raise ValueError(f"Reported API {path.name} does not match the selected test {stem}")
    return path, name


def write_report(session, package, exitstatus):
    """Write the provenance report the caller asked for, or nothing at all."""
    config = session.config
    report = config.getoption("--runtime-report")
    if not report or exitstatus != 0:
        return
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension

    stems = sorted({Path(argument).stem for argument in config.args if Path(argument).stem.startswith("test_")})
    stem = stems[0][len("test_"):] if stems else ""
    api, module_name = resolve_api(session, package, stem)
    extension = Path(load_extension().__file__).resolve()

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    checked = DEVICE_PROOF["verified"]
    Path(report).write_text(json.dumps({
        "api": str(api), "api_sha256": digest(api), "api_module": module_name,
        "extension": str(extension), "extension_sha256": digest(extension),
        "mindspore": str(Path(ms.__file__).resolve()), "version": ms.__version__,
        "device": int(os.environ.get("DEVICE_ID", "0")), "device_type": "npu" if checked else "",
        "device_checks": checked,
        "device_check": ("common.artifacts.check_output_devices accepted every returned tensor "
                         "on npu:0") if checked else "Contract-only checks; no numerical device output was verified",
    }, indent=2) + "\n", encoding="utf-8")
