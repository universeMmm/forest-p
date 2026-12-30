"""Check physical Qwen recovery receipts independently of PyTorch and SSH."""

from benchmarks.check_qwen_macs import _frames
from benchmarks.compare_qwen_cluster import _hash, _integer, _number, _require
from benchmarks.qwen_cluster import _digest, _verify_end
from benchmarks.qwen_queue_quality import validate_run
from benchmarks.summarize_qwen_trials import TOLERANCE


_STEPS, _SPLIT = 32, 16
_CURSORS = dict(reference=0, same=_SPLIT, shrink=_SPLIT, repeat=_STEPS)


def _boundary(report, phase, single):
    state = report["recovery"]
    cursor = _CURSORS[phase]
    for key in ("resumed_from_step", "executed_steps", "interval", "checkpoint_bytes"):
        _integer(state[key], key, 0 if key in ("resumed_from_step", "executed_steps") else 1)
    _hash(state["checkpoint_sha256"], "checkpoint digest")
    _require(state["resumed_from_step"] == cursor and state["executed_steps"] == _STEPS - cursor
             and state["interval"] == 8 and state["omit_frozen"] is True, "Incorrect commit boundary")
    retired = state["retired_samples_by_rank"]
    _require(retired == ([_SPLIT] if single else []), "Wrong retired sample count")
    for count in retired:
        _integer(count, "retired samples")
    _require(("adapter_export" in report) == (phase != "repeat"), "Unexpected or missing export")
    if phase != "repeat":
        export = report["adapter_export"]
        _hash(export["sha256"], "export weights")
        _hash(export["config_sha256"], "export config")
        for key in ("bytes", "tensor_count", "parameter_count"):
            _integer(export[key], key)
        raw = report["contract"]["trainable_parameters"] * 4
        _require(export["parameter_count"] == 540672 and export["tensor_count"] == 96
                 and raw < export["bytes"] < raw + 65536, "Incorrect Q/V export")


def _workers(report, hosts, cursor, single):
    workers, history = report["workers"], report["history"]
    _require(isinstance(workers, list) and len(workers) == (1 if single else 2), "Wrong worker count")
    digest = _digest(history)
    for rank, worker in enumerate(workers):
        for field in ("rank", "node_rank", "resumed_from_step"):
            _integer(worker[field], field, 0)
        for field in ("cpu_threads", "microbatch_size"):
            _integer(worker[field], field)
        _number(worker["trainer_init_seconds"], "trainer initialization")
        _hash(worker["adapter_sha256"], "adapter digest")
        _require(worker["host_sha256"] == hosts[rank] and worker["device"] == "mps"
                 and worker["torch"] == "2.15.0" and worker["cpu_threads"] == 4
                 and worker["microbatch_size"] == 1, "Unexpected worker identity or settings")
        _require(worker["trajectory_sha256"] == digest, "Trajectory digest mismatch")
        for key in ("starts", "samples"):
            _require(isinstance(worker[key], list), "Invalid shard receipts")
            for value in worker[key]:
                _integer(value, key, 0 if key == "starts" else 1)
    _verify_end(report["contract"], workers, history, cursor=cursor)
    # Store measurements describe only this invocation. The public optimizer
    # count includes the restored prefix, which has no new traffic.
    _frames(dict(report, optimizer_steps=_STEPS - cursor), "single_a" if single else "pair")


def _phase(reports, phase, hosts):
    ref, report = reports["reference"], reports[phase]
    cursor = _CURSORS[phase]
    single = phase in ("shrink", "repeat")
    contract = dict(ref["contract"], mode="single", devices=["mps"]) if single else ref["contract"]
    _require(report["contract"] == contract, "Training contract changed")
    _require(report["physical_hosts_checked"] is (not single)
             and report.get("ssh_tunnel", False) is (not single)
             and report["transport"] == ("FileStore" if single else "TCPStore"), "Wrong transport")
    _boundary(report, phase, single)
    _require("Includes any checkpoint and export operations" in report["time_scope"] and
             all(report[k] == ref[k] for k in ("byte_scope", "time_scope")), "Inconsistent time or byte scope")
    for key in ("wall_seconds", "training_seconds", "validation_before_seconds", "validation_seconds"):
        _number(report[key], key, positive=True)
    _require(report["wall_seconds"] >= report["training_seconds"] + report["validation_before_seconds"]
             + report["validation_seconds"], "Inconsistent wall time")
    for key in ("validation_before", "validation_loss"):
        _number(report[key], key)
    _require(report["validation_loss"] < report["validation_before"] == ref["validation_before"],
             "Unexpected initial or final validation loss")
    for key in ("optimizer_steps", "valid_tokens", "validation_tokens"):
        _integer(report[key], key)
        _require(report[key] == ref[key], f"Wrong {key}")
    history = report["history"]
    _require(isinstance(history, list) and len(history) == _STEPS, "Incomplete trajectory")
    for i, row in enumerate(history):
        _number(row["loss"], "training loss")
        _integer(row["valid_tokens"], "step tokens")
        _require(row["valid_tokens"] == ref["history"][i]["valid_tokens"], "Token sequence changed")
        _require(row["allocations"] == ([2] if single and i >= _SPLIT else [1, 1]), "Incorrect sample assignment")
    _workers(report, hosts, cursor, single)

    target_name = "shrink" if phase == "repeat" else "reference"
    target = reports[target_name]
    _require(history[:cursor] == target["history"][:cursor], "Committed prefix changed")
    gap = max(abs(a["loss"] - b["loss"]) for a, b in zip(history, target["history"], strict=True))
    validation_gap = abs(report["validation_loss"] - target["validation_loss"])
    _require(max(gap, validation_gap) <= TOLERANCE, "Recovery exceeded loss tolerance")
    adapter = report["workers"][0]["adapter_sha256"]
    if phase != "shrink":
        _require(history == target["history"] and validation_gap == 0
                 and adapter == target["workers"][0]["adapter_sha256"], "Non-identical same-topology replay")
    if phase == "same":
        _require(report["adapter_export"] == ref["adapter_export"], "Same-topology export changed")
    state = report["recovery"]
    if phase == "repeat":
        _require(all(state[k] == target["recovery"][k] for k in ("checkpoint_sha256", "checkpoint_bytes")),
                 "Completed restart changed checkpoint")
    return dict(cursor=cursor, new_steps=_STEPS - cursor, valid_tokens=report["valid_tokens"],
                adapter_matches_reference=adapter == ref["workers"][0]["adapter_sha256"],
                compared_with=target_name, max_step_loss_gap=gap, validation_gap=validation_gap,
                validation_loss=report["validation_loss"], checkpoint_bytes=state["checkpoint_bytes"],
                retired_samples_by_rank=state["retired_samples_by_rank"])


def verify_quality(reports, seed, hosts):
    """Check one 32-step dev51 seed and both restart routes from step 16.

    hosts are the verified physical host digests or their public aliases,
    coordinator first. The caller verifies checkpoint payloads and exports.
    """
    try:
        _require(reports.keys() == _CURSORS.keys(), "Wrong set of recovery phases")
        _require(len(hosts) == len(set(hosts)) == 2, "Expected two distinct hosts")
        for host in hosts:
            _hash(host, "host digest")
        # Only the uninterrupted reference has a full set of shard receipts.
        # Use the fixed workload gate, excluding checkpoint and export metadata
        # which are checked separately. These are not speed-comparison inputs.
        ref = reports["reference"]
        validate_run({k: v for k, v in ref.items() if k not in ("recovery", "adapter_export")}, "pair", seed)
        return {name: _phase(reports, name, hosts) for name in _CURSORS}
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed recovery receipt ({exc})") from exc
