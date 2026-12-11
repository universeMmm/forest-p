"""Report publication and paired statistics for training benchmarks."""

import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile


def write_json_atomic(path, value, *, overwrite=True, trailing_newline=False, **formatting):
    """Stage a complete JSON report beside its destination before publishing it."""
    stream = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8")
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, allow_nan=False, **formatting)
            if trailing_newline:
                stream.write("\n")
        if overwrite:
            os.replace(temporary, path)
        else:
            # Publishing a hard link fails atomically if another writer already won.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def effect(ratios, *, fraction_saved=False):
    """Geometric mean across independent seeds and paired bootstrap interval."""
    def transform(log_mean):
        return (1 - math.exp(-log_mean) if fraction_saved else math.expm1(log_mean)) * 100

    logs = [math.log(value) for value in ratios]
    n = len(logs)
    result = dict(n=n, percent=transform(statistics.mean(logs)), ci95_percent=None)
    if n > 1:
        rng = random.Random(2026)
        draws = sorted(transform(statistics.mean(rng.choices(logs, k=n))) for _ in range(10000))
        result["ci95_percent"] = [draws[249], draws[9749]]
    return result


def paired(off, on):
    if set(off) != set(on) or not off:
        raise ValueError("A complete pair of results is required for every seed")
    seeds = sorted(off)
    speed = [on[s]["steady_tokens_s"] / off[s]["steady_tokens_s"] for s in seeds]
    outcome = dict(seeds=seeds, throughput_change=effect(speed))
    if any("fixed_budget" in run for run in (*off.values(), *on.values())):
        budgets = {run.get("fixed_budget", {}).get("step") for run in (*off.values(), *on.values())}
        if len(budgets) != 1 or None in budgets:
            raise ValueError("All paired runs must report the same fixed training budget")
        ratios = [off[s]["fixed_budget"]["seconds"] / on[s]["fixed_budget"]["seconds"] for s in seeds]
        outcome["fixed_budget_time_saved"] = effect(ratios, fraction_saved=True)
    comparable = [s for s in seeds if off[s]["target_s"] is not None and on[s]["target_s"] is not None]
    outcome["both_reached_quality"] = comparable
    outcome["time_saved"] = None
    if len(comparable) == len(seeds):
        ratios = [off[s]["target_s"] / on[s]["target_s"] for s in seeds]
        outcome["time_saved"] = effect(ratios, fraction_saved=True)
        outcome["time_saved"]["speedup_x"] = statistics.geometric_mean(ratios)
        outcome["time_saved"]["median_seconds_saved"] = statistics.median(off[s]["target_s"] - on[s]["target_s"]
                                                                           for s in seeds)
    return outcome


def summarize(runs):
    engines = sorted({r["engine"] for r in runs}, key=("eager", "compile").index)
    groups = {(engine, enabled): {} for engine, enabled in itertools.product(engines, (False, True))}
    for run in runs:
        group = groups[run["engine"], run["enabled"]]
        if run["seed"] in group:
            raise ValueError(f"Duplicate seed for {run['engine']}, enabled={run['enabled']}")
        group[run["seed"]] = run
    absolute = {}
    for (engine, enabled), group in groups.items():
        key = f"{engine}_{'on' if enabled else 'off'}"
        values = list(group.values())
        peaks = [r["peak_allocated_bytes"] for r in values if r["peak_allocated_bytes"] is not None]
        absolute[key] = {
            "median_tokens_s": statistics.median(r["steady_tokens_s"] for r in values),
            "median_step_p50_ms": statistics.median(r["p50_step_ms"] for r in values),
            "median_step_p95_ms": statistics.median(r["p95_step_ms"] for r in values),
            "max_peak_allocated_GiB": max(peaks) / (1024 ** 3) if len(peaks) == len(values) else None,
            "median_final_loss": statistics.median(r["validation"][-1]["loss"] for r in values),
            "reached_target": sum(r["target_s"] is not None for r in values),
            "median_target_s": (statistics.median(r["target_s"] for r in values)
                                if all(r["target_s"] is not None for r in values) else None),
        }
        if all("fixed_budget" in r for r in values):
            absolute[key].update(
                median_fixed_budget_s=statistics.median(r["fixed_budget"]["seconds"] for r in values),
                median_fixed_budget_loss=statistics.median(r["fixed_budget"]["loss"] for r in values),
            )
    contrasts = {engine: paired(groups[engine, False], groups[engine, True]) for engine in engines}
    summary = dict(absolute=absolute, paired=contrasts, versus_fastest_observed_native=None,
                   interval="Percentile bootstrap of the paired geometric mean, 10000 resamples over seeds; descriptive for selected fastest native")
    if len(engines) < 2:
        return summary
    best_speed = max(engines, key=lambda engine: absolute[f"{engine}_off"]["median_tokens_s"])
    best_by_metric = {"throughput_engine": best_speed}
    for engine in engines:
        delta = paired(groups[best_speed, False], groups[engine, True])
        best_by_metric[f"{engine}_on_throughput_change"] = delta["throughput_change"]
    eligible = [engine for engine in engines if absolute[f"{engine}_off"]["median_target_s"] is not None]
    best_by_metric["time_to_quality_engine"] = None
    if eligible:
        best_time = min(eligible, key=lambda engine: absolute[f"{engine}_off"]["median_target_s"])
        best_by_metric["time_to_quality_engine"] = best_time
        for engine in engines:
            delta = paired(groups[best_time, False], groups[engine, True])
            best_by_metric[f"{engine}_on_time_saved"] = delta["time_saved"]
    summary["versus_fastest_observed_native"] = best_by_metric
    return summary


def markdown(result):
    workload = result.get("workload", "tiny")
    lines = [f"# Tiny Shakespeare {workload} · {result['device'].upper()} 训练对照", ""]
    if result["cpu_native_control"]:
        lines.extend(["CPU 上开关两组均执行原生 PyTorch，差值反映对照组运行波动。", ""])
    if result["quick"]:
        lines.extend(["本次为短程诊断，训练预算为 6 步。", ""])
    lines.extend([
             "| 模式 | 有效 token/s | 步时 P50 / P95（ms） | 峰值显存（GiB） | 达标时间（s） | 达标次数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, row in result["absolute"].items():
        target = row["median_target_s"]
        wall = "未全部达标" if target is None else f"{target:.2f}"
        count = len(result["paired"][name.split("_")[0]]["seeds"])
        peak = row["max_peak_allocated_GiB"]
        memory = "未采集" if peak is None else f"{peak:.3f}"
        lines.append(f"| {name} | {row['median_tokens_s']:.1f} | {row['median_step_p50_ms']:.2f} / "
                     f"{row['median_step_p95_ms']:.2f} | {memory} | "
                     f"{wall} | {row['reached_target']}/{count} |")

    def describe(effect):
        if effect is None:
            return "未全部达标"
        interval = effect["ci95_percent"]
        detail = f"[{interval[0]:+.2f}%, {interval[1]:+.2f}%]" if interval else "单对样本"
        return f"{effect['percent']:+.2f}% {detail}"

    lines.extend(["", "| 开启相对关闭 | 吞吐变化（95% 区间） | 达标时间节省（95% 区间） |",
                  "| --- | ---: | ---: |"])
    for mode, delta in result["paired"].items():
        lines.append(f"| {mode} | {describe(delta['throughput_change'])} | {describe(delta['time_saved'])} |")
    budgets = {mode: delta for mode, delta in result["paired"].items() if "fixed_budget_time_saved" in delta}
    if budgets:
        lines.extend(["", "| 固定训练预算 | 关闭耗时（s） | 开启耗时（s） | 关闭 / 开启验证损失 | 时间节省（95% 区间） |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for mode, delta in budgets.items():
            off, on = (result["absolute"][f"{mode}_{arm}"] for arm in ("off", "on"))
            lines.append(f"| {mode} | {off['median_fixed_budget_s']:.2f} | {on['median_fixed_budget_s']:.2f} | "
                         f"{off['median_fixed_budget_loss']:.4f} / {on['median_fixed_budget_loss']:.4f} | "
                         f"{describe(delta['fixed_budget_time_saved'])} |")
    if result["competitors"]:
        lines.extend(["", "| 模式与竞品 | 比较方向 | 吞吐变化 | 达标时间节省 |",
                      "| --- | --- | ---: | ---: |"])
        for key, group in result["competitors"].items():
            for direction, delta in group["paired"].items():
                which = "竞品相对原生" if direction == "competitor_vs_native" else "forest-p 相对竞品"
                lines.append(f"| {key} | {which} | {describe(delta['throughput_change'])} | "
                             f"{describe(delta['time_saved'])} |")
    lines.extend(["", "各轮验证曲线和设备信息保存在同目录的运行记录中。最佳原生配置对照和逐项统计见 "
                  "[summary.json](summary.json)。"])
    return "\n".join(lines) + "\n"
