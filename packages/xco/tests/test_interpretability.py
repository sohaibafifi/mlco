"""Structural sparsity and logit explanations on a single construction."""

import json
from pathlib import Path

import numpy as np
import pytest

import xco
from xco.cli import main
from xco.models import Leaf, Split

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_split_only_concept_and_exact_structural_zeros():
    m = xco.Rule("tsp", ["delta", "progress", "regret"])
    m.root = Split(1, 0.3, 0, Split(1, 0.8, 1, 2))
    m.leaves = [Leaf(np.zeros(3), np.ones(3), np.array([a, 0, 0]), 8) for a in (0, 1e-20, -1)]
    c = xco.model_complexity(m)
    assert (c.active_concepts, c.concepts, c.split_concepts) == (2, 3, 1)
    assert c.concept_sparsity_pct == pytest.approx(100 / 3)
    assert c.nonzero_slopes == 2 and c.slope_sparsity_pct == pytest.approx(700 / 9)
    assert (c.splits, c.nodes, c.leaves, c.max_depth) == (2, 5, 3, 2)
    assert c.mean_leaf_depth == pytest.approx(5 / 3)
    m.root = 0
    with pytest.raises(ValueError, match="Unreachable"):
        xco.model_complexity(m)


def test_ties_and_forced_decisions_do_not_shrink_explanations(tmp_path):
    path = tmp_path / "rule.json"
    model = xco.Linear.from_weights(["dist"], [0], 3, [0], [1])
    xco.save_rule(path, "tsp_append", model)
    profile = xco.interpret(dict(problem="tsp", coords=[[0, 0], [1, 1], [0, 2], [4, 2]]), path)
    assert profile.model.concept_sparsity_pct == 100
    assert profile.model.max_depth == profile.summary()["mean_winner_depth"] == 0
    assert profile.counts.kinds == {"single": 1, "tie": 2}
    assert profile.summary()["mean_msx_size"] is None
    pooled = xco.DecisionCounts(
        kinds={"dominance": 2, "msx": 1}, supporting={"dist": 1}, negative_bias=1
    )
    pooled.add(profile.counts)
    s = pooled.summary()
    assert s["decisions"] == 6 and s["msx_pct"] == pytest.approx(100 / 6)
    assert s["mean_msx_size"] == 2 and s["mean_msx_concepts"] == 1 and s["msx_with_bias_pct"] == 100


def test_named_terms_account_for_every_msx_component(capsys):
    case = EXAMPLES / "vrptw50.json"
    rule = EXAMPLES / "vrptw50-39-dfo-seed6.json"
    main(["interpret", "--rule", str(rule)])
    structure = json.loads(capsys.readouterr().out)
    assert structure["concepts"] == 39 and structure["leaves"] == 2
    main(["interpret", "--rule", str(rule), str(case)])
    out = json.loads(capsys.readouterr().out)
    counts = out["counts"]
    s = out["summary"]
    explanations = xco.solve(case, rule, explain=True).explanations
    assert explanations is not None
    assert s["decisions"] == 50 and s["msx"] == 49 and s["mean_winner_depth"] == 1
    p = sum(a for a, _, _ in explanations)
    n = sum(b for _, b, _ in explanations)
    assert p == sum(counts["supporting"].values()) + counts["positive_bias"]
    assert n == sum(counts["opposing"].values()) + counts["negative_bias"]
    assert s["mean_msx_size"] == pytest.approx((p + n) / 49)
    assert s["mean_msx_concepts"] < s["mean_msx_size"]


@pytest.mark.parametrize("problem", ["tsp", "cvrp", "vrptw"])
def test_single_construction_returns_last_insertion_unchanged(monkeypatch, problem, tmp_path):
    """No alternate starts, second trajectory, route repair or post-search."""
    if problem == "tsp":
        model = xco.Linear.from_weights(["delta"], [-1], 0, [0], [1])
        path = tmp_path / "tsp.json"
        xco.save_rule(path, "tsp", model)
        case = xco.make_instance("tsp", [[0, 0], [1, 0], [2, 1], [0, 3], [2, 3]])
    elif problem == "cvrp":
        path = EXAMPLES / "cvrp50-21-seed6.json"
        case = xco.load_instance(EXAMPLES / "cvrp50.json")
    else:
        path = EXAMPLES / "vrptw50-39-dfo-seed6.json"
        case = xco.load_instance(EXAMPLES / "vrptw50.json")
    rule = xco.load_rule(path)
    cls = type(xco.routing_policy(case, rule).problem)
    initial, step = cls.initial, cls.step
    history = []

    def begin(self, inst):
        assert not history
        history.append(initial(self, inst))
        return history[0]

    def insert(self, inst, state, action):
        assert state == history[-1]
        state = step(self, inst, state, action)
        history.append([*state] if problem == "tsp" else [list(r) for r in state])
        return state

    monkeypatch.setattr(cls, "initial", begin)
    monkeypatch.setattr(cls, "step", insert)
    monkeypatch.setattr(cls, "starts", lambda *_: pytest.fail("alternate start requested"))
    monkeypatch.setattr("xco.policy.multistart", lambda *_: pytest.fail("multi-start requested"))

    def check(result):
        assert len(history) - 1 == len(case.xy) - (2 if problem == "tsp" else 1)
        assert result.routes == ([history[-1][1:]] if problem == "tsp" else history[-1])
        history.clear()

    raw = xco.solve(case, rule)
    check(raw)
    explained = xco.solve(case, rule, explain=True)
    check(explained)
    profile = xco.interpret(case, rule)
    check(profile.solution)
    assert profile.solution == explained and raw.routes == explained.routes
