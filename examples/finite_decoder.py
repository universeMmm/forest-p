"""A finite list of padded lengths, usable with forest-p plan, train and resume."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import variable_decoder
else:
    import sys
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import variable_decoder


LENGTHS = (16, 16, 16, 16, 16, 128, 64, 16, 64, 128, 64, 128)


def make_job():
    job = variable_decoder.make_job(steps=len(LENGTHS), lengths=LENGTHS, batch_size=5)
    return replace(job, step_classes=LENGTHS)


def workload_revision(job):
    # The CLI already identifies this file. Also bind the imported model and data code.
    return sha256(Path(variable_decoder.__file__).read_bytes()).hexdigest()


def compare(result, job):
    return variable_decoder.compare(result, job)


if __name__ == "__main__":
    import json

    job = make_job()
    result = job.local("finite-example", device="cpu").run(check=lambda job, result: compare(result, job))
    print(json.dumps(result.report["check"], allow_nan=False))
