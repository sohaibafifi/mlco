"""Portable XCO v1 rules. JSON never loads objects from a training runtime."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .models import Leaf, Scorer, Split

_SCHEMA = "neuro-co-xco/v1"


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("XCO parameters must be finite numbers")
    return float(value)


class Rule(Scorer):
    """A fitted scorer paired with the construction that defines its concepts."""

    def __init__(self, construction: str, names: list[str]) -> None:
        super().__init__(names)
        if not isinstance(construction, str) or not construction:
            raise ValueError("Missing XCO construction")
        self.construction = construction

    @classmethod
    def from_json(cls, data: str | bytes) -> Rule:
        try:
            return cls._parse(json.loads(data))
        except (OverflowError, RecursionError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid XCO rule JSON") from error

    @classmethod
    def _parse(cls, payload: Any) -> Rule:
        if not isinstance(payload, dict) or payload.get("schema") != _SCHEMA:
            raise ValueError(f"Expected an XCO rule with schema {_SCHEMA}")
        names = payload.get("concepts")
        if not isinstance(names, list):
            raise ValueError("Expected an ordered list of XCO concepts")
        rule = cls(payload.get("construction", ""), names)
        if payload.get("scoring") not in ("logit", "probability"):
            raise ValueError("XCO scoring must be logit or probability")
        rule.probability = payload["scoring"] == "probability"

        def vector(values: Any) -> np.ndarray:
            if not isinstance(values, list) or len(values) != len(names):
                raise ValueError("Expected one XCO parameter per concept")
            return np.array([_number(x) for x in values])

        def parse_node(node: Any) -> Split | int:
            if isinstance(node, dict):
                if set(node) == {"mean", "scale", "weights", "bias"}:
                    rule.leaves.append(
                        Leaf(
                            vector(node["mean"]),
                            vector(node["scale"]),
                            vector(node["weights"]),
                            _number(node["bias"]),
                        )
                    )
                    return len(rule.leaves) - 1
                if (
                    set(node) == {"concept", "threshold", "left", "right"}
                    and node["concept"] in names
                ):
                    return Split(
                        names.index(node["concept"]),
                        _number(node["threshold"]),
                        parse_node(node["left"]),
                        parse_node(node["right"]),
                    )
            raise ValueError("Invalid XCO rule node")

        rule.root = parse_node(payload.get("root"))
        return rule


def load_rule(path: str | Path) -> Rule:
    return Rule.from_json(Path(path).read_bytes())


def save_rule(path: str | Path, construction: str, model: Scorer) -> None:
    """Write a fitted rule with its full-precision parameters and scoring convention."""
    Path(path).write_text(rule_json(construction, model), encoding="utf-8")


def rule_json(construction: str, model: Scorer) -> str:
    if not model.leaves:
        raise ValueError("Fit the XCO scorer before exporting it")
    if not isinstance(construction, str) or not construction:
        raise ValueError("Missing XCO construction")

    def export(node: Split | int) -> dict[str, Any]:
        if isinstance(node, Split):
            return dict(
                concept=model.names[node.column],
                threshold=node.threshold,
                left=export(node.left),
                right=export(node.right),
            )
        leaf = model.leaves[node]
        return dict(
            mean=leaf.mean.tolist(),
            scale=leaf.scale.tolist(),
            weights=leaf.weights.tolist(),
            bias=leaf.bias,
        )

    payload = dict(
        schema=_SCHEMA,
        construction=construction,
        concepts=model.names,
        scoring="probability" if model.probability else "logit",
        root=export(model.root),
    )
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"
