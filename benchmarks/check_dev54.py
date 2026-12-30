"""Replay all fifteen dev54 records shipped in the source tree without training.

Run with python -IBS benchmarks/check_dev54.py in a trusted checkout. An optional
wheel is inspected as an archive, never imported. Rebuilt wheels can match the
source modules without being the binary that produced the archived observations.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MEASURED = "58f89c295155cb35dde34e40f435b00915b582c2352c4105e37cae9e4a946eb5"
MODULES = "d75312f411b25adde8b12b8c1275cd1c7e8acaa837cafd1dc8802a7235ae0396"
REQUIREMENTS = "requirements-darwin-arm64-py310-lora.txt"
REQUIREMENTS_SHA256 = "a8fa0efbe3f52803f9f0b07d905ba99f14e8f892e59dce0cc9160d187f727f92"
FLOOR = {"torch": "2.7.0", "transformers": "4.51.0", "peft": "0.17.0", "forest-p": "0.5.0.dev54"}
# Each of rounds 2 to 4 used its own candidate. The first did not record a wheel digest.
CANDIDATES = {
    1: None,
    2: "67dff7a18f0dcb9632dac96b7d8e927272747e155fbe3fe345106cc348c0d496",
    3: "5fc5bc30623641d8dde160da3b03cc6b184954619554ce938969ed98b3c0f9ca",
    4: "33675b32fe85db1f0734476625ecd88a6f6b5ada0d9f8081991a046c62ced15c",
}
# Keep the required input list explicit. A missing file must not reduce coverage.
RECORDS = (
    (1, "validate_finite_plan", "finite-m5"),
    (2, "validate_hf_templates", "hf-templates-cpu"),
    (2, "validate_hf_templates", "hf-templates-mps"),
    (3, "validate_required_hosts", "required-cpu"),
    (3, "validate_required_hosts", "required-mps"),
    (4, "validate_experiment_cli", "experiment-cli-m5"),
    (6, "validate_pair_queue", "pair-queue-m5"),
    (6, "validate_queue_recovery", "queue-recovery-cpu"),
    (7, "check_finite_switch", "finite-switch-m5"),
    (8, "validate_cli", "minimum-cli-cpu"),
    (8, "validate_cli", "minimum-cli-mps"),
    (8, "validate_hf_templates", "minimum-templates-cpu"),
    (8, "validate_hf_templates", "minimum-templates-mps"),
    (8, "validate_required_hosts", "minimum-required-cpu"),
    (8, "validate_required_hosts", "minimum-required-mps"),
)


def module_digest(source):
    paths = [source / "forest_p_prepare.py", *(source / "forest_p").rglob("*.py")]
    files = {p.relative_to(source).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    return sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(script, *args):
    command = [sys.executable, "-IBS", HERE / (script + ".py"), *args]
    child = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    if child.returncode:
        detail = child.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(f"{script} failed: {detail[-1] if detail else child.returncode}")
    return json.loads(child.stdout)


def check_floor(script, data):
    if script == "validate_cli":
        checks = data["calls"]["doctor"]["result"]["checks"]
        if (checks["python"] != "3.10.21" or checks["platform"] != "darwin"
                or checks["torch"] != FLOOR["torch"] or data["trainer_version"] != FLOOR["forest-p"]
                or data["hf"] is not False or data["summary"]["commands"] != 8):
            raise ValueError("Unexpected minimum-version CLI environment")
    elif script == "validate_hf_templates":
        if not data["lora"] or any(data["versions"][k] != version for k, version in FLOOR.items()):
            raise ValueError("Unexpected minimum-version template environment")
    elif data["version"] != FLOOR["forest-p"]:
        raise ValueError("Unexpected minimum-version recovery build")


def replay(stage, script, name):
    record = HERE / (name + "-dev54.json")
    raw = record.read_bytes()
    data = json.loads(raw)
    # The CLI receipt identifies its version and recipe, not a wheel digest.
    wheel = None if script == "validate_cli" else CANDIDATES.get(stage, MEASURED)
    if data.get("wheel_sha256") != wheel:
        raise ValueError(f"Unexpected wheel for {name}")
    result = run(script, "--check", record)
    if record.read_bytes() != raw:
        raise ValueError(f"Recording changed during replay: {name}")
    device = name.rsplit("-", 1)[1]
    if device in ("cpu", "mps") and data.get("device") != device:
        raise ValueError(f"Wrong device for {name}")
    if stage == 8:
        check_floor(script, data)
    return dict(round=stage, sha256=sha256(raw).hexdigest(), wheel_sha256=wheel,
                validation=result)


def check(wheel=None):
    modules = module_digest(ROOT / "python")
    if modules != MODULES:
        raise ValueError("The Python sources differ from the measured dev54 modules")
    if sha256((HERE / REQUIREMENTS).read_bytes()).hexdigest() != REQUIREMENTS_SHA256:
        raise ValueError("Changed reference requirements")
    supplied = None
    if wheel is not None:
        inspected = run("check_wheel", wheel.resolve(strict=True))
        supplied = dict(version=inspected["version"], sha256=inspected["sha256"],
                        modules=inspected["modules"], measured=inspected["sha256"] == MEASURED)
    records = {name: replay(stage, script, name) for stage, script, name in RECORDS}
    return dict(passed=True, scope="archived results only", trained=False, records=len(records),
                minimum_versions=FLOOR, requirements_sha256=REQUIREMENTS_SHA256,
                modules_sha256=modules, measured_wheel_sha256=MEASURED, supplied_wheel=supplied,
                checks={k: {key: value for key, value in v.items() if key != "validation"}
                        for k, v in records.items()},
                templates=records["hf-templates-cpu"]["validation"]["models"],
                queue_trainings=records["pair-queue-m5"]["validation"]["trainings"],
                held_out_comparisons=records["finite-switch-m5"]["validation"]["comparisons"],
                rejected_restores=records["finite-switch-m5"]["validation"]["rejected_restores"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Also inspect this wheel against the checkout")
    args = parser.parse_args()
    try:
        summary = check(args.wheel)
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(json.dumps(summary, allow_nan=False, indent=2))
