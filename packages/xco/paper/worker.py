"""One independent paper job; importable by spawned workers on macOS and Linux."""

from pathlib import Path

import xco

from . import panels, study
from .interpret import _profile

# Each worker receives the immutable panel once rather than once per rule.
_CASES: dict[str, list[panels.Case]] = {}


def set_cases(cases):
    global _CASES
    _CASES = cases


def run_job(stage: str, problem: str, job: study.Job, root: Path):
    if stage == "train":
        study.train(job, root / "rules")
    elif stage == "infer":
        study.infer(job, root, _CASES[problem])
    else:
        rule = xco.load_rule(root / "rules" / f"{job.name}.json")
        for _ in _profile(root, job, _CASES[problem], rule):
            pass  # populate the checked cache; aggregate on the main process
