"""Check the dev53 two-Mac controls and the installed single-root CLI.

Only collect_shrink loads trusted local model state. The public verifier
compares the real CLI receipt and the history from its final checkpoint
without inventing a second cluster report or loading any model code.
"""
from hashlib import sha256
from pathlib import Path

from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _checkpoint_key, _digest, _json
from benchmarks.qwen_link_state import _check, _generation, _history
from benchmarks.qwen_reconnect_quality import verify_runs
from benchmarks.summarize_qwen_trials import TOLERANCE, _load


RECIPE = Path(__file__).resolve().parents[1] / "examples/qwen_resume_root.py"
ORDERS = (["reference", "fault", "same", "shrink"], ["fault", "shrink", "same", "reference"])


def collect_shrink(folder, checkpoint):
    """Read a completed CLI job and compare exported tensors with its own checkpoint."""
    import torch
    from safetensors.torch import load_file
    from forest_p._cli_training import report

    from examples.qwen_recover import generations

    command = _load(folder / "command.json")
    report_path, adapter = folder / "report.json", folder / "adapter"
    result = _load(report_path)
    checked = report(report_path, verify_export=adapter)
    _require(checked["export_verified"] is True and checked["export"] == result["export"]
             and checked["quality_ok"] is True and checked["command"] == "resume-root",
             "Unverified root export")
    cfg = _load(adapter / "adapter_config.json")
    _require(cfg["peft_type"] == "LORA" and cfg["r"] == 8 and cfg["lora_alpha"] == 16
             and cfg["inference_mode"] is True and sorted(cfg["target_modules"]) == ["q_proj", "v_proj"]
             and cfg.get("base_model_name_or_path") is None, "Wrong CLI adapter configuration")
    path, digest = _generation(checkpoint, 32)
    _require(generations(checkpoint) == command["after"] and command["after"][-1]["sha256"] == digest,
             "Root checkpoint files changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    expected = {name.removesuffix(".default.weight") + ".weight": state["model"][name]
                for name, _, _, trainable in state["schema"]["params"] if trainable}
    _require(len(expected) == 96 and weights.keys() == expected.keys()
             and all(w.dtype == torch.float32 and torch.equal(w, expected[k]) for k, w in weights.items()),
             "CLI adapter does not match the final checkpoint")
    history = [{k: row[k] for k in ("allocations", "loss", "valid_tokens")} for row in state["history"]]
    _require(result["check"]["trajectory_sha256"] == _digest(history), "Different root trajectory")
    return dict(command=command, report=result, history=history)


def _interruption(job):
    cmd, failure = job["command"], job["failure"]
    root, peer = cmd["exit_codes"]
    cut, notice = cmd["cut"], cmd["peer_failure"]
    _require(root != 0 and 0 < peer < 255 and notice["exit_code"] == peer
             and failure["network_error"] is True and type(failure["ack_timeout"]) is bool,
             "Expected a confirmed helper failure on the training channel")
    _integer(failure["timeouts"], "timeouts", 0)
    _integer(cut["closed"], "closed endpoints", 2)
    _integer(notice["exit_code"], "peer exit code")
    for event in (cut, notice):
        for key, value in event.items():
            if key.endswith("_seconds"):
                _number(value, key, positive=True)
    when, observed = cut["disconnected_seconds"], notice["observed_seconds"]
    _require(cut["step"] == 16 and when - cut["observed_seconds"] >= .45
             and when <= observed <= notice["requested_seconds"] - 1 < cmd["seconds"] - 1,
             "Incorrect disconnect or shutdown chronology")
    return cmd["seconds"] - when, observed - when


def _command(name, job, prefix, state):
    cmd = job["command"]
    ok, single = name != "fault", name == "shrink"
    resume = name in ("same", "shrink")
    _require(cmd["pair"] is (not single) and cmd["resume"] is resume and cmd["shrink"] is single
             and cmd["export"] is True and cmd["report_published"] is ok and cmd["adapter_published"] is ok
             and ("report" in job) is ok and ("failure" in job) is (not ok)
             and (cmd["cut"] is None) is ok and ("peer_failure" in cmd) is (not ok),
             "Unexpected launch or publication")
    codes = cmd["exit_codes"]
    _require(isinstance(codes, list) and len(codes) == (1 if single else 2)
             and all(type(code) is int and (code == 0) == ok for code in codes), "Unexpected worker exit")
    _number(cmd["seconds"], "command seconds", positive=True)
    if ok:
        wall = job["report"]["elapsed_seconds" if single else "wall_seconds"]
        _number(wall, "training command seconds", positive=True)
        _require(wall <= cmd["seconds"], "Missing worker time")
    rows = cmd["after"]
    _require([r["step"] for r in rows] == ([8, 16, 24, 32] if ok else [8, 16]),
             "Wrong checkpoint boundaries")
    for row in rows:
        _integer(row["step"], "step")
        _integer(row["bytes"], "bytes")
        _hash(row["sha256"], "checkpoint")
        _require(row["intact"] is True and row["sha256"] == row["expected"], "Damaged checkpoint")
    _require(len({r["sha256"] for r in rows}) == len(rows), "Repeated checkpoint")
    _require(_json(cmd["before"]) == _json(prefix if resume else [])
             and (not resume or _json(rows[:2]) == _json(prefix)), "Wrong restart copy")
    _require(rows[-1]["sha256"] == state["checkpoint_sha256"]
             and rows[-1]["bytes"] == state["checkpoint_bytes"], "Different audited checkpoint")
    if name in ("reference", "same"):
        recovery = job["report"]["recovery"]
        _require(all(recovery[k] == state[k] for k in ("checkpoint_sha256", "checkpoint_bytes")),
                 "Cluster report names a different checkpoint")
    return cmd["seconds"]


def _cli(job, ref, state, workload):
    receipt, history = job["report"], job["history"]
    _require(receipt["sha256"] == _digest({k: v for k, v in receipt.items() if k != "sha256"}),
             "Wrong CLI receipt checksum")
    _require(receipt["protocol"] == "forest-p-local-v1" and receipt["trainer_version"] == "0.5.0.dev53"
             and receipt["command"] == "resume-root" and receipt["workload"] == workload
             and receipt["recipe_sha256"] == sha256(RECIPE.read_bytes()).hexdigest()
             and receipt["devices"] == ["mps"] and receipt["omit_frozen"] is True
             and receipt["has_check"] is receipt["quality_ok"] is True, "Wrong root recipe or command")
    for key, expected in dict(seed=ref["contract"]["seed"], steps=32, optimizer_steps=32,
                              resumed_from_step=16, valid_tokens=2978).items():
        _integer(receipt[key], key, 0)
        _require(receipt[key] == expected, f"Wrong CLI {key}")
    selection = receipt["selection"]
    _require(selection["source"] == "manual" and selection["action"] == "direct"
             and selection["reason"] == "explicit_group" and selection["candidates"] == []
             and len(selection["selected_ranks"]) == 1, "Unexpected selection")
    rank, = selection["selected_ranks"]
    _integer(rank, "selected rank", 0)
    _require([(r["node"], r["device"]) for r in selection["roster"] if r["rank"] == rank] == [(0, "mps")],
             "Wrong selected root")
    expected = dict(batch_size=2, initial_ranks=2, checkpoint_interval=8, executed_steps=16,
                    samples_by_rank=[48], retired_samples_by_rank=[16])
    _require(_json(receipt["recovery"]) == _json(expected), "Wrong recovery accounting")
    check = dict(quality_ok=True, validation_tokens=375, validation_before=ref["validation_before"],
                 adapter_parameters=540672, executed_steps=16, adapter_sha256=state["adapter_sha256"],
                 frozen_sha256=ref["contract"]["frozen_sha256"], trajectory_sha256=state["history_sha256"])
    _require(_json(receipt["check"]) == _json(check)
             and check["adapter_sha256"] != ref["contract"]["initial_adapter_sha256"],
             "Root check disagrees with the committed state")
    export = receipt["export"]
    for key in ("sha256", "config_sha256"):
        _hash(export[key], key)
    for key in ("bytes", "parameter_count", "tensor_count"):
        _integer(export[key], key)
    _require(export["format"] == "peft_qv" and export["parameter_count"] == 540672
             and export["tensor_count"] == 96 and export["bytes"] == ref["adapter_export"]["bytes"],
             "Wrong root adapter export")
    for key in ("check_seconds", "export_seconds"):
        _number(receipt[key], key)
    _require(receipt["check_seconds"] + receipt["export_seconds"] <= receipt["elapsed_seconds"],
             "Root check or export exceeds total runtime")
    _require(_json(history[:16]) == _json(ref["history"][:16])
             and all(row["valid_tokens"] == target["valid_tokens"]
                     and _json(row["allocations"]) == "[2]"
                     for row, target in zip(history[16:], ref["history"][16:], strict=True)),
             "Incorrect root prefix, token counts or allocations")
    _number(receipt["validation"], "validation", positive=True)
    step_gap = max(abs(a["loss"] - b["loss"]) for a, b in zip(history, ref["history"], strict=True))
    gap = abs(receipt["validation"] - ref["validation_loss"])
    _require(receipt["validation"] < ref["validation_before"] and max(step_gap, gap) <= TOLERANCE,
             "Root validation or training loss outside tolerance")
    return dict(cursor=16, new_steps=16, valid_tokens=receipt["valid_tokens"], compared_with="reference",
                adapter_matches_reference=check["adapter_sha256"] == ref["workers"][0]["adapter_sha256"],
                validation_gap=gap, max_step_loss_gap=step_gap, validation_loss=receipt["validation"],
                retired_samples_by_rank=[16], checkpoint_bytes=state["checkpoint_bytes"])


def verify_trial(trial, hosts):
    """Replay one public seed. Both exit delays start at the TCPStore disconnect."""
    try:
        seed, jobs, summary = trial["seed"], trial["jobs"], trial["states"]
        _integer(seed, "seed", 0)
        _require(trial["order"] == ORDERS[1 - seed % 2] and set(jobs) == set(ORDERS[0]),
                 "Wrong trial order or missing jobs")
        ref, same = jobs["reference"]["report"], jobs["same"]["report"]
        pair = verify_runs(ref, same, hosts, single=False)
        _check(summary)
        phases = summary["phases"]
        contract = {k: v for k, v in ref["contract"].items()
                    if k not in ("initial_adapter_sha256", "trainable_parameters", "frozen_sha256")}
        key = sha256(_checkpoint_key(contract).encode()).hexdigest()
        _integer(summary["seed"], "state seed", 0)
        _require(seed == contract["seed"] == summary["seed"] and key == summary["workload_sha256"],
                 "Wrong workload or seed")
        prefix = jobs["fault"]["command"]["after"]
        histories = dict(reference=ref["history"], fault=ref["history"][:16],
                         same=same["history"], shrink=jobs["shrink"]["history"])
        timings = {}
        for phase, history in histories.items():
            state = phases[phase]
            for k in ("cursor", "adamw_step", "adamw_states", "rng_ranks"):
                _integer(state[k], k)
            timings[phase] = _command(phase, jobs[phase], prefix, state)
            _require(all(state[k] == v for k, v in _history(history, phase).items()),
                     "Checkpoint and trajectory disagree")
            if phase in ("reference", "same"):
                workers = jobs[phase]["report"]["workers"]
                _require(all(w["adapter_sha256"] == state["adapter_sha256"] for w in workers),
                         "Cluster adapter changed after commit")
        stopped, peer = _interruption(jobs["fault"])
        shrink = _cli(jobs["shrink"], ref, phases["shrink"], key)
        return dict(seed=seed, timings=timings, stopped_seconds=stopped, peer_exit_seconds=peer,
                    same=pair, shrink=shrink)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed root trial ({exc})") from exc
