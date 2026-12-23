"""Optional C++ inference. Prepare the rule and instance outside timed solves."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np

from .routing import Instance, TimeWindowInstance, TSPInstance
from .rule import Rule, rule_json


def _extension():
    try:
        module = import_module("_xco_native")
        if not hasattr(module, "Rule"):
            raise ImportError("old extension")
        return module
    except ImportError as error:
        raise ImportError(
            "Install or rebuild xco-native: pip install ./packages/xco/native"
        ) from error


def load_rule(rule: Rule | str | Path):
    """Compile an exported XCO rule once. The C++ loader checks the schema and vocabulary."""
    data = rule_json(rule.construction, rule) if isinstance(rule, Rule) else Path(rule).read_bytes()
    return _extension().Rule.from_json(data)


def prepare(case: Instance):
    """Retain the exact cost matrix, including published rounding and explicit weights."""
    ctor = _extension().Instance
    if isinstance(case, TSPInstance):
        return ctor(case.D, case.xy, 0, case.hull)
    if isinstance(case, TimeWindowInstance):
        rows = np.stack((case.demand, case.ready, case.due, case.service))
        return ctor(case.D, rows, case.Q, [])
    return ctor(case.D, case.demand, case.Q, [])
