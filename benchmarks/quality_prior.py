"""Estimate a stopping horizon from completed, independently seeded decoder reports."""
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

from benchmarks import hybrid_decoder_scaling as decoder
from benchmarks.compare_qwen_cluster import _finite, _hash, _integer, _number, _unique
from benchmarks.validate_quality import check_trajectory


def _initial_digest(config, weights):
    """Match the worker's state_dict order even if a fixture was reserialized."""
    # Construct only the CPU schema, once per launch. Do not copy the fixture
    # into another model or advance the caller's random stream.
    torch = decoder.torch
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = decoder.tiny.TinyDecoder(65, enabled=True, norm_layout="legacy", config=config)
        shapes = {name: t.shape for name, t in model.state_dict().items()}
    del model
    if shapes != {name: t.shape for name, t in weights.items()}:
        raise ValueError("Invalid decoder fixture parameter names or shapes")
    return decoder.common.tensor_digest((name, weights[name]) for name in shapes)


def _check_timing(row):
    goal = row["quality_target"]
    loop, cost = goal["training_with_validation_seconds"], goal["validation_seconds"]
    _number(loop, "training_with_validation_seconds", positive=True)
    _number(cost, "validation_seconds", positive=True)
    # The final observation precedes device synchronization and the worker
    # barrier. Its elapsed time is a lower bound, not the full loop duration.
    if (goal["trajectory"][-1]["elapsed_seconds"] > loop
            or abs(cost - math.fsum(p["seconds"] for p in goal["trajectory"])) > 1e-8
            or abs(loop - cost - row["training_seconds"]) > 1e-8):
        raise ValueError("Inconsistent prior validation times or training duration")
    if "phase_clock" in row:
        clock = row["phase_clock"]
        for name in ("training_start", "training_end", "validation_start", "validation_end"):
            _number(clock[name], name)
        if (not clock["training_start"] < clock["training_end"] <= clock["validation_start"] <= clock["validation_end"]
                or abs(clock["training_end"] - clock["training_start"] - loop) > 1e-8):
            raise ValueError("Inconsistent prior phase clock")


def _check_progress(row, args, length):
    """Check the published trajectory against every worker's committed data cursor."""
    goal, validation = row["quality_target"], row["validation"]
    for field in ("max_steps", "validate_every"):
        _integer(goal[field], field)
    _number(goal["target_loss"], "target_loss")
    if type(goal["reached"]) is not bool:
        raise ValueError("Invalid prior quality status")
    if goal["reached"]:
        _integer(goal["first_hit_step"], "first_hit_step")
        _integer(goal["first_hit_tokens"], "first_hit_tokens")
        _number(goal["first_hit_seconds"], "first_hit_seconds", positive=True)
    if (validation["device"] != "cpu" or validation["operators"] != "native"
            or validation["tokens"] != decoder.VALIDATION_TOKENS):
        raise ValueError("Different prior validation protocol")
    _number(validation["loss"], "validation loss")
    _number(row["training_seconds"], "training_seconds", positive=True)
    for point in goal["trajectory"]:
        for field in ("step", "tokens"):
            _integer(point[field], field)
        _number(point["loss"], "loss")
        _number(point["seconds"], "validation duration", positive=True)
        _number(point["elapsed_seconds"], "elapsed_seconds", positive=True)
    check_trajectory(row, target=args.target_loss, every=args.validate_every, limit=goal["max_steps"])
    _check_timing(row)

    workers, history, caps = row["workers"], row["history"], row["microbatches"]
    if not workers or len(caps) != len(workers) or len(row["devices"]) != len(workers):
        raise ValueError("Incomplete prior worker records")
    for step in history:
        _integer(step["step"], "step")
        _number(step["loss"], "training loss")
        if len(step["allocations"]) != len(workers):
            raise ValueError("Incomplete prior allocations")
    _hash(row["final_weights_sha256"], "final_weights_sha256")
    for i, worker in enumerate(workers):
        _integer(caps[i], "microbatch size")
        samples = sum(step["allocations"][i] for step in history)
        if (worker["rank"] != i or worker["device"] != row["devices"][i]
                or worker["microbatch_size"] != caps[i] or len(worker["microbatch_ranges"]) != row["steps"]
                or worker["samples"] != samples or worker["tokens"] != samples * length
                or any(worker[k] != row[k] for k in ("fixture_identity", "source_sha256", "final_weights_sha256"))):
            raise ValueError("Prior workers disagree on inputs, progress or committed parameters")
    decoder.coverage(workers, history, SimpleNamespace(batch=args.batch, microbatches=caps))


def _observe(raw, args, config, sources, valid, seeds, inputs, weights):
    row = json.loads(raw, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
    seed, identity = row["seed"], row["fixture_identity"]
    if type(seed) is not int or seed in seeds:
        raise ValueError("Each prior quality report needs a different seed from this job and other priors")
    if (row["model"] != "TinyDecoder" or row["workload"] != config.name
            or row["workload_config"] != decoder.workload_signature(config)
            or row["parameter_count"] != decoder.PARAMETER_COUNTS[config.name]
            or row["precision"] != "float32" or row["norm_layout"] != "legacy"
            or row["batch"] != args.batch or row["sequence_length"] != config.length
            or row["announce_next_length"] is not False or any(n != config.length for n in row["sequence_lengths"])
            or row["source_sha256"] != sources):
        raise ValueError("Different prior code, decoder, batch or sequence schedule")
    opt = row["optimizer"]
    _integer(opt["steps"], "optimizer steps")
    if (opt["name"] != "AdamW" or opt["lr"] != decoder.tiny.LR
            or opt["fused"] is not False or opt["foreach"] is not False):
        raise ValueError("Different prior optimizer")
    if (set(identity) != {"corpus", "valid", "train", "initial_weights"}
            or identity["corpus"] != decoder.train.CORPUS_SHA or identity["valid"] != valid):
        raise ValueError("Different prior corpus, validation set or length schedule")
    _hash(identity["train"], "train digest")
    _hash(identity["initial_weights"], "initial weights digest")
    if identity["train"] in inputs or identity["initial_weights"] in weights:
        raise ValueError("Prior quality reports must have independent batches and initial weights")
    _check_progress(row, args, config.length)
    seeds.add(seed)
    inputs.add(identity["train"])
    weights.add(identity["initial_weights"])

    goal = row["quality_target"]
    hit = goal["first_hit_step"]
    # A last, off-schedule check only exists because the older job ended.
    # Neither that check nor an unreached target establishes a saving.
    if hit is None:
        reason = "not_reached"
    elif hit % args.validate_every:
        reason = "off_schedule"
    else:
        reason = "hit" if hit <= args.steps else "capped"
    return dict(seed=seed, sha256=sha256(raw).hexdigest(), max_steps=goal["max_steps"],
                first_hit_step=hit, used_steps=hit if reason == "hit" else args.steps, reason=reason)


def estimate(args, paths):
    """Read each report once, before selection. Keep only scalar evidence in the new report."""
    if (not args.fixture or getattr(args, "num_nodes", 1) != 1
            or getattr(args, "length_cycle", None) is not None or getattr(args, "lengths", None) is not None):
        raise ValueError("--prior-quality requires one host and a fixed-length --fixture")
    if (type(args.target_loss) not in (float, int) or not math.isfinite(args.target_loss) or args.target_loss < 0
            or type(args.validate_every) is not int or args.validate_every < 1):
        raise ValueError("--prior-quality requires --target-loss and --validate-every")
    _integer(args.steps, "steps")
    _integer(args.batch, "batch")
    config, sources = decoder.configured_workload(args), decoder.source_hashes()
    fixture = decoder.fixture(args)
    digest = decoder.common.tensor_digest
    valid = digest([("valid", fixture["valid"])])
    inputs = {digest([("train", fixture["train"])])}
    weights = {_initial_digest(config, fixture["weights"])}
    del fixture
    seeds = {args.seed}
    observations = []
    for i, path in enumerate(paths, 1):
        try:
            raw = Path(path).read_bytes()
            observations.append(_observe(raw, args, config, sources, valid, seeds, inputs, weights))
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
            raise ValueError(f"Invalid --prior-quality report {i}: {exc}") from exc
    if not observations:
        raise ValueError("At least one prior quality report is required")
    n = len(observations)
    expected = sorted(row["used_steps"] for row in observations)[n // 2]
    return dict(method="upper_median", expected_steps=expected, count=n, single_seed=n == 1, observations=observations)
