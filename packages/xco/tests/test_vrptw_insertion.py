"""Archived CVRPTW50 training and portable inference."""

import json
from pathlib import Path

import numpy as np
import pytest

import xco
from xco import vrptw
from xco.cli import main
from xco.insertion import _pack
from xco.routing import TimeWindowInstance

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_opening_is_customer_specific_but_regret_keeps_the_fallback():
    instance = xco.make_instance(
        "cvrptw",
        [[0, 0], [1, 0], [1.5, 0], [3, 0]],
        demand=[0, 1, 1, 2],
        capacity=2,
        time_windows=[[0, 10]] * 4,
    )
    problem = xco.CVRPTWEmpty(3, 2)
    state = problem.initial(instance)
    assert state == [] and problem.starts(instance) == [[]]
    state = problem.step(instance, state, [1, 0, 0])
    actions = problem.actions(instance, state)
    assert actions.tolist() == [[2, 0, 0], [2, 0, 1], [3, 1, 0]]
    rows = problem.concepts(instance, state, actions)
    assert rows[0, problem.concept_names.index("regret")] > 0
    assert rows[:, problem.concept_names.index("fit_routes")].tolist() == [1, 1, 0]


@pytest.mark.parametrize(
    ("arm", "vehicles", "distance"),
    [("dfo", 14, 19.77885067334397), ("cma", 14, 19.726889807542637)],
)
def test_archived_rule_is_standalone(arm, vehicles, distance):
    rule = xco.load_rule(EXAMPLES / f"vrptw50-39-{arm}-seed6.json")
    assert rule.names == vrptw.COLUMNS and len(rule.names) == 39
    solution = xco.solve(EXAMPLES / "vrptw50.json", rule, explain=True)
    assert solution.explanations is not None and len(solution.explanations) == 50
    assert len(solution.routes) == vehicles and solution.objective == pytest.approx(distance)
    with pytest.raises(ValueError, match="does not match"):
        xco.solve(EXAMPLES / "cvrp50.json", rule)


def test_native_and_python_agree_on_each_selected_move_and_feature():
    native = pytest.importorskip("_xco_native")
    case = xco.load_instance(EXAMPLES / "vrptw50.json")
    assert isinstance(case, TimeWindowInstance)
    rule = xco.load_rule(EXAMPLES / "vrptw50-39-dfo-seed6.json")
    policy = xco.routing_policy(case, rule)
    problem = policy.problem
    trees = _pack(rule)[None]
    attrs = np.array([[case.demand, case.ready, case.due, case.service]])
    costs, encoded, audit = native.evaluate_tw(case.D[None], attrs, [case.Q], trees, 2, True)
    state = problem.initial(case)
    for record in audit[0, 0]:
        actions = problem.actions(case, state)
        X = problem.concepts(case, state, actions)
        idx = int(policy.score(X).argmax())
        np.testing.assert_array_equal(record[40:43], actions[idx])
        np.testing.assert_allclose(record[:39], X[idx, policy.columns], atol=1e-10)
        assert record[-1] == pytest.approx(policy.raw(X)[idx])
        state = problem.step(case, state, actions[idx])
    assert len(state) == encoded[0, 0, -1]
    assert costs[0, 0] == pytest.approx(xco.validate_routes(case, state))
    trees[0, 0, 2] = 0
    with pytest.raises(ValueError, match="child"):
        native.evaluate_tw(case.D[None], attrs, [case.Q], trees, 1, False)
    with pytest.raises(ValueError, match="inputs"):
        native.evaluate_tw(case.D[None], attrs[:, :, :-1], [case.Q], trees, 1, False)


@pytest.mark.parametrize(
    "bad",
    [
        dict(steps=0),
        dict(width=21),
        dict(workers=0),
        dict(distribution="bad"),
        dict(optimizer="bad"),
    ],
)
def test_invalid_training_options(bad):
    with pytest.raises(ValueError):
        xco.train_vrptw(**bad)


def test_paired_initial_states_and_disabled_impact_columns():
    assert not vrptw._initial(42, True)[1:, 1:].any()
    with pytest.raises(ValueError, match="seed"):
        vrptw._initial(42, False)
    for seed in range(6, 16):
        tree = vrptw._initial(seed, False)
        assert not tree[1:, 33:40].any() and tree[1:, 1:33].any()
        assert len(vrptw._export(tree, 32).names) == 32
        assert len(vrptw._export(tree, 39).leaves) == 2


@pytest.mark.parametrize("optimizer", ["paired-dfo", "cma-es"])
def test_fit_round_trip_and_reproducibility(tmp_path, optimizer):
    pytest.importorskip("_xco_native")
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    file = tmp_path / "rule.json"
    before = np.random.get_state()
    main(
        [
            "train-vrptw",
            "--optimizer",
            optimizer,
            "--steps",
            "2",
            "--workers",
            "2",
            "--out",
            str(file),
        ]
    )
    for a, b in zip(before, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(a, b)
    other = xco.train_vrptw(optimizer=optimizer, steps=2, workers=1)
    np.testing.assert_array_equal(_pack(other), _pack(xco.load_rule(file)))
    assert json.loads(file.read_text())["construction"] == "cvrptw_empty"
    reduced = xco.train_vrptw(
        optimizer=optimizer, width=32, cold_start=True, steps=1, distribution="original"
    )
    assert reduced.names == other.names[:32]
    assert xco.solve(EXAMPLES / "vrptw50.json", reduced).objective > 0


def test_adaptive_screening_repeats_a_confirmed_split():
    pytest.importorskip("_xco_native")
    fit = vrptw._Search(6, 39, "solomon", False, 2)
    for step in range(1, 101):
        fit.paired(step, 600)
        if step == 50:
            assert not fit.specialize(0)
    assert fit.specialize(1)
    rule = vrptw._export(fit.current(), 39)
    assert len(rule.leaves) == 3
    assert xco.solve(EXAMPLES / "vrptw50.json", rule).objective > 0
