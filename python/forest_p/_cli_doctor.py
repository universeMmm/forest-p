"""Offline checks for a single explicit TrainingJob.local device."""

from dataclasses import replace
import platform
import re
import sys
from tempfile import TemporaryDirectory

from ._optional import optional_torch


_ATOL = 2.e-4
_KEY = "forest-p-doctor-transformer-v1"


def _recipe(torch):
    from .training import TrainingJob

    def build():
        nn = torch.nn
        fp32 = dict(device="cpu", dtype=torch.float32)
        layer = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, batch_first=True, dropout=0., **fp32)
        return nn.Sequential(nn.TransformerEncoder(layer, 1, enable_nested_tensor=False), nn.Linear(8, 2, **fp32))

    def batch(step, start, stop, device):
        generator = torch.Generator(device="cpu").manual_seed(307 + step)
        x = torch.randn(3, 4, 8, device="cpu", generator=generator, dtype=torch.float32)
        return x[start:stop].to(device)

    def loss(model, x):
        return torch.nn.functional.mse_loss(model(x), x[..., :2])

    def validate(model):
        return loss(model, batch(-1, 0, 3, next(model.parameters()).device)).item()

    def optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=.02, momentum=.5)

    return TrainingJob(build, optimizer, batch, loss, validate=validate, steps=4,
                       batch_size=3, microbatch_size=2, seed=473)


def _reference(torch, job):
    """Independent CPU loop with a single update over all three samples."""
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.default_generator.manual_seed(job.seed)
        model = job.model_factory()
        optimizer = job.optimizer_factory(model)
        losses = []
        for index in range(job.steps):
            x = job.batch(index, 0, job.batch_size, "cpu")
            optimizer.zero_grad(set_to_none=True)
            mse = (model(x) - x[..., :2]).square().mean()
            losses.append(mse.item())
            mse.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            x = job.batch(-1, 0, job.batch_size, "cpu")
            validation = (model(x) - x[..., :2]).square().mean().item()
        return dict(reference_model=model, reference_optimizer=optimizer, losses=losses, validation=validation)


def _run(job, device, *, directory=None, resume=False):
    plan = job.local(_KEY, device=None if resume else device, checkpoint_dir=directory, resume=resume)
    result = plan.run()
    # MPS tensors may report mps:0, whereas the launch inventory uses mps.
    names = {device, "mps:0"} if device == "mps" else {device}
    if (result.report["devices"] != [device]
            or any(str(p.device) not in names for p in result.model.parameters())
            or result.selection["source"] != ("checkpoint" if resume else "manual")
            or result.report["optimizer_steps"] != job.steps):
        raise ValueError("Unexpected device, routing or update count")
    return result


def _exercise(torch, report):
    from .validation import check_training

    device = report["device"]
    job = _recipe(torch)
    full = _run(job, device)
    report["stage"] = "checkpoint"
    with TemporaryDirectory(prefix="forest-p-doctor-") as folder:
        prefix = _run(replace(job, steps=2), device, directory=folder)
        report["stage"] = "resume"
        resumed = _run(job, device, directory=folder, resume=True)
        cursor = resumed.report["resumed_from_step"]
        if cursor != 2 or resumed.report["history"][:cursor] != prefix.report["history"]:
            raise ValueError("Unexpected resume cursor or prefix")
    report["stage"] = "compare"
    reference = _reference(torch, job)
    continuous = dict(reference_model=full.model, reference_optimizer=full.optimizer,
                      losses=[row["loss"] for row in full.report["history"]], validation=full.validation)
    # check_training raises on non-finite values and mismatches, including SGD momentum.
    return dict(steps=job.steps, resumed_from_step=cursor, validation=resumed.validation,
                batch_size=job.batch_size, microbatch_size=job.microbatch_size, atol=_ATOL, rtol=0.,
                continuous_vs_cpu=check_training(full, **reference, atol=_ATOL, rtol=0.),
                resumed_vs_cpu=check_training(resumed, **reference, atol=_ATOL, rtol=0.),
                resumed_vs_continuous=check_training(resumed, **continuous, atol=_ATOL, rtol=0.))


def doctor(device: str = "cpu", *, train: bool = False) -> dict:
    """Check prerequisites, optionally running and verifying a disposable training job."""
    checks = dict(python=platform.python_version(), platform=sys.platform)
    report = dict(passed=False, device=None, stage="arguments", train=train is True, checks=checks)

    def fail(code, hint):
        return dict(report, error=code, hint=hint)

    if (type(train) is not bool or not isinstance(device, str)
            or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]{0,2})", device)
            or (device.startswith("cuda:") and int(device[5:]) > 127)):
        return fail("invalid_arguments", "Choose cpu, mps or cuda:N with a visible index from 0 to 127.")
    report.update(stage="torch", device=device)
    try:
        torch, _ = optional_torch()
        if torch is None:
            return fail("torch_unavailable", 'Install a compatible build with python -m pip install "torch>=2.7".')
        version = re.match(r"[0-9]+(?:\.[0-9]+)+", str(torch.__version__))
        checks["torch"] = version.group() if version else None
        report["stage"] = "device"
        if device == "mps" and not torch.backends.mps.is_available():
            return fail("mps_unavailable", "Check MPS support in macOS and PyTorch or explicitly select cpu.")
        if device.startswith("cuda:"):
            if torch.version.cuda is None:
                return fail("torch_no_cuda", "Install a CUDA-enabled build of PyTorch in this environment.")
            if not torch.cuda.is_available():
                return fail("cuda_unavailable", "Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
            count = checks["visible_cuda_devices"] = torch.cuda.device_count()
            if int(device[5:]) >= count:
                return fail("cuda_index_out_of_range", "Select a visible CUDA device index starting at zero.")
        checks["device_available"] = True
        report["stage"] = "store"
        dist = getattr(torch, "distributed", None)
        if not (dist and dist.is_available() and callable(getattr(dist, "FileStore", None))):
            return fail("store_unavailable", "Install PyTorch with torch.distributed.FileStore support.")
        checks["file_store_available"] = True
        if train:
            report["stage"] = "training"
            checks["training"] = _exercise(torch, report)
    except Exception:
        # Native and filesystem errors can include private paths or host information.
        hints = {
            "device": "Check device and driver availability in PyTorch.",
            "store": "Check torch.distributed.FileStore support in PyTorch.",
            "training": "Check PyTorch operator support on the selected device and temporary file access.",
            "checkpoint": "Check that the temporary directory supports writes and atomic hard links.",
            "resume": "Check checkpoint access and device availability.",
            "compare": "Training or recovery differs from the reference. Repeat with cpu as a baseline.",
        }
        return fail(report["stage"] + "_failed", hints.get(report["stage"], "Check the PyTorch installation."))
    return dict(report, passed=True, stage="complete")
