"""从目录外运行 forecast 或 masked_gpt，预览本机设备并核对整批参考。"""
import argparse
from dataclasses import replace
import json


def run_part(job, workload, *, device=None, checkpoint_dir=None, resume=False, preview_only=False, **options):
    plan = job.local(workload, device=device, checkpoint_dir=checkpoint_dir, resume=resume, **options)
    preview = plan.preview()
    return preview, None if preview_only else plan.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("forecast", "masked_gpt"))
    parser.add_argument("--steps", type=int, default=4, help="含已完成步数的总目标")
    parser.add_argument("--device", default="auto", help="auto、cpu、mps 或 cuda:N")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or (args.resume and (not args.checkpoint_dir or args.device != "auto")):
        parser.error("请输入正步数。恢复时请给出断点目录，并由断点决定设备。")
    if args.recipe == "forecast":
        import forecast as recipe
    else:
        import masked_gpt as recipe
    job = replace(recipe.make_job(), steps=args.steps)
    workload = f"{args.recipe}-seed-{job.seed}-v1"
    preview, result = run_part(job, workload, device=args.device, checkpoint_dir=args.checkpoint_dir,
                               resume=args.resume, preview_only=args.preview_only)
    output = dict(preview=preview)
    if result is not None:
        output.update(devices=result.report["devices"], source=result.selection["source"],
                      validation=result.validation, resumed_from_step=result.report.get("resumed_from_step", 0),
                      check=recipe.compare(result, job))
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
