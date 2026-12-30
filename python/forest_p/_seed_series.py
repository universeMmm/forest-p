"""Run a fixed-device, ordered batch of verified seeds for ExperimentHistory."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Callable

from ._experiment_series import SeriesSpec


@dataclass(frozen=True)
class SeedSeries:
    """Adapt local seed training to ExperimentHistory.run_series and execute.

    seeds maps stable task names to distinct initializations in execution order.
    make_job() is called lazily inside the measured series. check(job, result)
    uses LocalTraining.run_seeds semantics. Only fresh, complete jobs qualify.
    Use the same base and history workload across seeds only if they represent
    interchangeable work. Include model, inputs, checks and loading policy
    revisions in those keys. The series clock includes factory and check time,
    excluding work done before entry such as starting the host interpreter.
    """

    seeds: Mapping[str, int]
    make_job: Callable
    check: Callable
    base: str

    def __post_init__(self):
        from ._training_series import _validate_seeds

        if not callable(self.make_job) or not callable(self.check):
            raise TypeError("make_job and check must be callable")
        if not isinstance(self.seeds, Mapping):
            raise TypeError("seeds must map ordered task names to seeds")
        entries = dict(self.seeds)
        object.__setattr__(self, "seeds", MappingProxyType(entries))
        self.spec("cpu")  # Validate the common task and base contract.
        _validate_seeds(tuple(entries.values()))

    def spec(self, device: str) -> SeriesSpec:
        """Describe this complete series on one explicit local device."""
        if type(device) is not str or not re.fullmatch(r"cpu|mps|cuda:(?:0|[1-9][0-9]*)", device):
            raise ValueError("SeedSeries requires an explicit cpu, mps or cuda:N device")
        return SeriesSpec(tuple(self.seeds), device, self.base)

    @contextmanager
    def open_series(self, spec):
        """Supply as the open_series callback. Each call opens one new series."""
        from .training import TrainingJob
        from ._training_series import _one, _plans

        if not isinstance(spec, SeriesSpec) or spec != self.spec(spec.resource):
            raise ValueError("Series order or base differs from the seed plan")
        job = self.make_job()
        if type(job) is not TrainingJob:
            raise TypeError("make_job must return a TrainingJob")
        if job.checkpoints is not None:
            raise ValueError("Use LocalTraining.run_seeds for checkpoints outside full-series timing")
        plans = _plans(job.local(self.base, device=spec.resource), tuple(self.seeds.values()), False)
        index = 0

        def run(task, resources, attempt):
            nonlocal index
            if (index >= len(plans) or task != spec.tasks[index] or resources != (spec.resource,)
                    or type(attempt) is not int or attempt != 1):
                raise ValueError("Expected the next task on the declared device, without retries")
            position = index
            index = len(plans)  # A failed task cannot be repeated in this session.
            row = _one(plans[position], self.check)
            index = position + 1
            return dict(quality_ok=True, **row)

        try:
            yield run
        finally:
            index = len(plans)
