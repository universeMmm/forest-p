"""Export and verify the two PEFT files on the submitting host, even for M4-only jobs."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import secrets
import shlex
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.qwen_mac_worker import (ROOT, SCRIPT, WORKER, _forward, _load, _remote,
                                         _wait_for_listener, flags, require)
from benchmarks.qwen_queue_quality import validate_run

ARTIFACTS = ("adapter_config.json", "adapter_model.safetensors")


def training_only(report):
    # The original timing study explicitly excludes exports. Only reuse its
    # numerical checks after separately requiring the export in this study.
    return {k: v for k, v in report.items() if k != "adapter_export"}


def verify_export(report, folder=None):
    export = report["adapter_export"]
    require("Includes any checkpoint and export operations" in report["time_scope"]
            and export["parameter_count"] == 540672 and export["tensor_count"] == 96
            and 540672 * 4 < export["bytes"] < 540672 * 4 + 65536, "Wrong adapter size or time scope")
    for key in ("config_sha256", "sha256"):
        value = export[key]
        require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), "Invalid export digest")
    if folder is None:
        return
    require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(ARTIFACTS),
            "Expected exactly the PEFT config and adapter")
    for name, key in zip(ARTIFACTS, ("config_sha256", "sha256")):
        path = folder / name
        require(not path.is_symlink() and path.is_file() and sha256(path.read_bytes()).hexdigest() == export[key],
                "Exported file digest mismatch")
    require((folder / ARTIFACTS[1]).stat().st_size == export["bytes"], "Incomplete adapter")
    config = _load(folder / ARTIFACTS[0])
    require(config["peft_type"] == "LORA" and config["r"] == 8 and config["lora_alpha"] == 16
            and config["inference_mode"] is True and sorted(config["target_modules"]) == ["q_proj", "v_proj"],
            "Unexpected PEFT configuration")


def _remote_job(args, remote, prefix, stage, log):
    # Keep the worker's own output under its private work directory. Only read
    # fixed filenames under the new random prefix, never unpack remote paths.
    command = shlex.join([*remote, "--output", prefix + "/report.json",
                         "--save-adapter", prefix + "/adapter"])
    subprocess.run(_remote(args, "mkdir " + prefix + " && exec " + command), check=True,
                   stdout=log, stderr=log, timeout=240)
    (stage / "adapter").mkdir()
    for name in ("report.json", *("adapter/" + f for f in ARTIFACTS)):
        with (stage / name).open("xb") as target:
            subprocess.run(_remote(args, f"cat {prefix}/{name}"), check=True,
                           stdout=target, stderr=log, timeout=40)


def deliver(args, root, seed, label, hosts):
    pair = label == "pair"
    prefix = "job" + secrets.token_hex(10)
    output = root / f"seed-{seed}"
    started = perf_counter()
    remote = [WORKER, "-IB", SCRIPT, *flags(args, seed, 1, prefix, pair=pair)]
    with TemporaryDirectory(dir=root) as temp, (root / f"{seed}.log").open("xb") as log:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        if label == "single_b":
            _remote_job(args, remote, prefix, stage, log)
        else:
            local = [args.worker_python, "-IB", ROOT / SCRIPT, *flags(args, seed, 0, prefix, pair=pair),
                     "--output", stage / "report.json", "--save-adapter", stage / "adapter"]
            context = _forward(args.ssh, args.host, args.port) if pair else nullcontext()
            with context, subprocess.Popen(local, stdin=subprocess.DEVNULL, stdout=log, stderr=log) as proc:
                try:
                    if pair:
                        _wait_for_listener(proc, args.port)
                        subprocess.run(_remote(args, "exec " + shlex.join(remote)), check=True,
                                       stdout=log, stderr=log, timeout=240)
                    require(proc.wait(timeout=240) == 0, f"Worker failed for seed {seed}")
                finally:
                    if proc.poll() is None:
                        proc.kill()
        report = _load(stage / "report.json")
        expected = hosts if pair else [hosts[int(label == "single_b")]]
        require([w["host_sha256"] for w in report["workers"]] == expected
                and 0 < report["wall_seconds"] <= perf_counter() - started, "Worker receipt mismatch")
        verify_export(report, stage / "adapter")
        validate_run(training_only(report), label, seed)
        require(not output.exists() and not output.is_symlink(), "Destination exists")
        stage.rename(output)
        return report
