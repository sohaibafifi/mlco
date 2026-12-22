"""Portability of fitted rules and the distinction between logits and probabilities."""

import json

import numpy as np
import pytest

from xco import Linear, ModelTree, Rule, load_rule, msx, save_rule
from xco.core import tied
from xco.models import Split


@pytest.mark.parametrize("kind", ["linear", "logit", "tree", "constant_leaves"])
def test_rule_round_trip(tmp_path, kind):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 3)) * [1, 2, 0.1] + [10, 5, 3]
    y = (X[:, 1] + rng.normal(size=len(X)) > 5).astype(int)
    names = ["delta", "regret", "edge_len"]
    if kind != "logit":
        pytest.importorskip("sklearn")
    if kind == "linear":
        model = Linear(names).fit(X, y)
    elif kind == "logit":
        model = Linear.from_weights(names, [0.1, 100, -3], 90.0, X.mean(0), X.std(0))
    else:
        if kind == "constant_leaves":
            y = (X[:, 1] > 5).astype(int)
        model = ModelTree(names, split_on=["regret"], min_leaf=10).fit(X, y)
        # Input just around a split catches comparison before float32 conversion.
        assert isinstance(model.root, Split)
        split = model.root.threshold
        X[:3, 1] = [np.nextafter(split, -np.inf), split, np.nextafter(split, np.inf)]
    path = tmp_path / "rule.json"
    save_rule(path, "tsp", model)
    rule = load_rule(path)
    assert rule.names == names and rule.construction == "tsp"
    for data in (X, X[:1], np.asfortranarray(X)):
        np.testing.assert_array_equal(rule.score(data), model.score(data))
        np.testing.assert_allclose(rule.contributions(data), model.contributions(data), atol=1e-14)
    with pytest.raises(ValueError, match="3 XCO concepts"):
        rule.score(X[:, :2])


def test_rule_rejects_malformed_data(tmp_path):
    path = tmp_path / "rule.json"
    save_rule(path, "tsp", Linear.from_weights(["delta"], [-1], 0, [0], [1]))
    data = json.loads(path.read_text())
    for bad in (
        {"schema": "unknown"},
        {"concepts": []},
        {"concepts": ["delta", "delta"]},
        {"root": {"concept": "absent", "threshold": 1, "left": {}, "right": {}}},
        {"root": {**data["root"], "bias": float("nan")}},
        {"root": {**data["root"], "weights": [2, 3]}},
        {"root": {**data["root"], "scale": [0]}},
    ):
        with pytest.raises(ValueError, match="XCO"):
            Rule.from_json(json.dumps({**data, **bad}))
    with pytest.raises(ValueError, match="JSON"):
        Rule.from_json(b"\x80\x04")
    with pytest.raises(ValueError, match="Fit"):
        save_rule(path, "tsp", ModelTree(["delta"]))
    assert json.loads(path.read_text()) == data


def test_minimal_sufficient_explanations():
    # 4 and 3 outweigh the disadvantage of 6, which needs both negative terms.
    assert msx([3, -4, 4, 1, -2]) == ([2, 0], [1, 4])
    assert msx([0, 1, 2]) == ([], [])
    assert tied([[12.5, 7.25, 0.5], [12.5, 7.25, 0.5 + 2**-19]])
    assert not tied([[0.3, 0.2], [0.3, 0.199]])
