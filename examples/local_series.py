"""在同一进程训练多个独立种子，每次与整批参考核对。"""
import argparse
from dataclasses import replace
import json


def run(recipe, args):
    job = replace(recipe.make_job(), steps=args.steps)
    # 数据和回放约定固定。引擎另按种子隔离断点，按首项与后续项隔离选择历史。
    plan = job.local(f"{args.recipe}-series-v1", device=args.device,
                     checkpoint_dir=args.checkpoint_dir, resume=args.resume,
                     history_dir=args.history_dir, local_fallback=args.local_fallback,
                     probe_budget_seconds=args.probe_budget_seconds)

    def check(current, result):
        verified = recipe.compare(result, current)
        history = result.report["history"]
        return dict(verified, validation=result.validation, losses=[r["loss"] for r in history],
                    token_counts=[r.get("valid_tokens") for r in history])

    if args.preview_only:
        return plan.preview_seeds(args.seeds, start_missing=args.start_missing)
    return plan.run_seeds(args.seeds, check=check, start_missing=args.start_missing)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("forecast", "masked_gpt"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=4, help="每个种子的目标总步数")
    parser.add_argument("--device", default="auto", help="auto、cpu、mps 或 cuda:N")
    parser.add_argument("--history-dir")
    parser.add_argument("--local-fallback", choices=("auto", "interval", "cpu", "mps"))
    parser.add_argument("--probe-budget-seconds", type=float)
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start-missing", action="store_true", help="续跑时允许启动未提交过断点的尾部任务")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if args.resume and (not args.checkpoint_dir or args.device != "auto"):
        parser.error("恢复需要断点目录，设备由已有断点决定。")
    if args.start_missing and not args.resume:
        parser.error("--start-missing 只能与 --resume 一起使用。")
    return args


if __name__ == "__main__":
    args = parse()
    if args.recipe == "forecast":
        import forecast as recipe
    else:
        import masked_gpt as recipe
    print(json.dumps(run(recipe, args), allow_nan=False))
