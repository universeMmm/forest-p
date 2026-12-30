"""Inspect devices, run a trusted PyTorch recipe or schedule checked experiments."""

import argparse
from contextlib import redirect_stdout
from importlib import metadata
import json
from pathlib import Path
import re
import sys

import forest_p


def _version():
    # A source checkout can precede a different installed wheel on sys.path.
    try:
        dist = metadata.distribution("forest-p")
    except metadata.PackageNotFoundError:
        return None
    if (dist.read_text("WHEEL") and
            Path(dist.locate_file("forest_p/__init__.py")).resolve() == Path(forest_p.__file__).resolve()):
        return dist.version
    return None


def _device(value):
    if (not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]{0,2})", value)
            or (value.startswith("cuda:") and int(value[5:]) > 127)):
        raise argparse.ArgumentTypeError("choose cpu, mps or cuda:N (index 0 to 127)")
    return value


def _auto(value):
    return value if value == "auto" else _device(value)


def _parse(argv):
    parser = argparse.ArgumentParser(prog="forest-p", description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", action="version", version="forest-p " + (_version() or "source"))
    commands = parser.add_subparsers(dest="command")
    from ._cli_experiments import arguments
    arguments(commands)
    commands.add_parser("devices", help="show hardware and PyTorch inventory")
    doctor = commands.add_parser("doctor", help="check the device and optionally train offline", allow_abbrev=False)
    doctor.add_argument("--device", type=_device, default="cpu")
    doctor.add_argument("--train", action="store_true", help="check Transformer training and checkpoint recovery")
    init = commands.add_parser("init", help="create an editable example without downloading data")
    init.add_argument("recipe", nargs="?", type=Path, default=Path("train.py"))
    init.add_argument("--template", choices=("linear", "bert", "gpt2", "qwen2", "qwen2-lora"),
                      default="linear", help="offline recipe, HF models use tiny random configurations")
    for name, help_text in (("plan", "preview device selection without training"),
                            ("train", "train from scratch"), ("resume", "continue on the saved device"),
                            ("resume-root", "after all workers stop, continue a static cluster job on its original rank 0")):
        cmd = commands.add_parser(name, help=help_text, allow_abbrev=False,
                                  description="Imports a trusted .py file and calls make_job(). " + help_text.capitalize())
        cmd.add_argument("recipe", type=Path, help="trusted Python file defining make_job()")
        cmd.add_argument("--steps", type=int, help="total batches including any committed prefix")
        cmd.add_argument("--workload", help=("original Checkpoints.workload, unless checkpoint_workload(job) supplies it"
                                             if name == "resume-root" else "revision of external data, imports and configuration"))
        cmd.add_argument("--checkpoint-dir", type=Path, required=name in ("resume", "resume-root"),
                         help="trusted directory for committed training state")
        cmd.add_argument("--checkpoint-interval", type=int,
                         help="commit at multiples of N in the full run and at completion (default 1)")
        cmd.add_argument("--omit-frozen", action="store_true",
                         help="omit frozen parameters from snapshots of a verified frozen_base job")
        cmd.set_defaults(resume_preview=False, local_fallback=None, reuse_calibrations=False)
        if name == "resume-root":
            cmd.add_argument("--device", type=_device, required=True, help="original rank 0 device")
            cmd.add_argument("--host", help="original host label if the launcher overrode the OS hostname")
            cmd.set_defaults(probe_budget_seconds=0., history_dir=None)
        elif name != "resume":
            cmd.add_argument("--device", type=_auto, default="auto", help="auto (default), cpu, mps or cuda:N")
            cmd.add_argument("--probe-budget-seconds", type=float, default=0.,
                             help="soft limit on new trials, default 0")
            cmd.add_argument("--history-dir", type=Path, help="reuse local timings, requires compare() and --workload")
            cmd.add_argument("--local-fallback", choices=("auto", "interval"),
                             help="use independent manual controls when ranking evidence is insufficient")
            cmd.add_argument("--reuse-calibrations", action="store_true",
                             help="allow consistent complete local trials in --history-dir to replace a new probe")
        else:
            cmd.set_defaults(device="auto", probe_budget_seconds=0., history_dir=None)
        if name != "plan":
            cmd.add_argument("--output", type=Path, help="save a receipt in a new JSON file")
            cmd.add_argument("--require-check", action="store_true", help="require compare(result, job) before training")
            export = cmd.add_mutually_exclusive_group()
            export.add_argument("--export-weights", type=Path, metavar="FILE",
                                help="save the full model state_dict, including any frozen parameters")
            export.add_argument("--export-adapter", type=Path, metavar="DIR",
                                help="save only a Q/V LoRA adapter in a new PEFT directory")
        else:
            cmd.add_argument("--resume", dest="resume_preview", action="store_true",
                             help="inspect the saved local device and remaining batches without training")
            cmd.set_defaults(output=None, require_check=False, export_weights=None, export_adapter=None)
    report = commands.add_parser("report", help="read a saved result without importing the recipe", allow_abbrev=False)
    report.add_argument("receipt", type=Path)
    report.add_argument("--verify-export", type=Path, metavar="PATH",
                        help="verify exported bytes against the receipt without deserializing weights")
    return parser.parse_args(argv)


def _command(args):
    if args.command in (None, "devices"):
        return forest_p.environment
    if args.command == "doctor":
        from ._cli_doctor import doctor
        return dict(doctor(args.device, train=args.train), trainer_version=_version())
    if args.command == "init":
        from importlib.resources import files
        if args.recipe.suffix != ".py":
            raise ValueError("Use a new .py file")
        resource = "_starter.py" if args.template == "linear" else "_hf_starter.py"
        source = files("forest_p").joinpath(resource).read_bytes()
        if args.template != "linear":
            source = source.replace(b'MODEL = "bert"', f'MODEL = "{args.template}"'.encode(), 1)
        with args.recipe.open("xb") as stream:
            stream.write(source)
        return dict(created=str(args.recipe), next_command="plan")
    if args.command == "experiments":
        from ._cli_experiments import execute
        return execute(args, _version())
    from ._cli_training import execute, report
    if args.command == "report":
        return report(args.receipt, verify_export=args.verify_export)
    return execute(args, _version())


def main(argv=None):
    args = _parse(argv)
    try:
        # Keep user logging separate from the command's single JSON document.
        with redirect_stdout(sys.stderr):
            data = _command(args)
        print(json.dumps(data, indent=2, allow_nan=False))
    except (Exception, SystemExit) as exc:
        print(json.dumps(dict(command=args.command, passed=False, error=type(exc).__name__,
                              message=str(exc))), file=sys.stderr)
        return 1
    if args.command == "doctor" and not data["passed"]:
        return 1
    if args.command == "experiments" and data["report"] is not None and not data["report"]["quality_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)

