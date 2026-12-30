"""Same-host timing of fresh single-device Qwen CLI runs. All units are seconds."""
import math


def record_phases(report, script_start, run_start, worker_start, train_start):
    """Convert local monotonic marks into durations before publishing the report."""
    before = report["validation_before_seconds"]
    validation = before + report["validation_seconds"]
    report["phase_seconds"] = dict(
        script_setup=run_start - script_start if script_start is not None else 0.0,
        startup=worker_start - run_start,
        loading=train_start - worker_start - before,
        training=report["training_seconds"],
        validation=validation,
        finalization=(report["wall_seconds"] - (train_start - run_start)
                      - report["training_seconds"] - report["validation_seconds"]),
    )


def _seconds(value, *, allow_zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not allow_zero and not value)):
        raise ValueError("Invalid Qwen timing")
    return value


def phase_seconds(report, process_seconds):
    """Validate the phase totals against an enclosing parent launch interval.

    script_setup starts at the first script timestamp (zero for direct run()
    calls). startup covers run() to worker entry. loading includes model, data,
    trainer and other setup except the first validation. validation combines
    pre- and post-training evaluation. finalization includes checks and worker
    exit up to the existing wall_seconds boundary. outside combines everything
    the parent alone observes, including interpreter entry and publication/exit.
    """
    phases = report.get("phase_seconds")
    keys = {"script_setup", "startup", "loading", "training", "validation", "finalization"}
    if (not isinstance(phases, dict) or set(phases) != keys
            or report.get("contract", {}).get("mode") != "single"
            or "recovery" in report or "adapter_export" in report):
        raise ValueError("Expected phase timings for a fresh single-device run")
    for key, value in phases.items():
        _seconds(value, allow_zero=key == "script_setup")
    wall = _seconds(report.get("wall_seconds"))
    inside = math.fsum(phases[k] for k in keys - {"script_setup"})
    validation = (_seconds(report.get("validation_before_seconds"))
                  + _seconds(report.get("validation_seconds")))
    if (phases["training"] != _seconds(report.get("training_seconds"))
            or phases["validation"] != validation
            or not math.isclose(inside, wall, abs_tol=1e-8, rel_tol=0)):
        raise ValueError("Inconsistent Qwen phase timings")
    elapsed = wall + phases["script_setup"]
    if _seconds(process_seconds) < elapsed:
        raise ValueError("Qwen phases exceed parent process interval")
    return dict(phases, outside=process_seconds - elapsed)
