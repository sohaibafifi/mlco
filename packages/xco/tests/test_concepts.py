"""Regression cases for XCO's routing actions, concept order, and expert labels."""

from __future__ import annotations

import numpy as np
import pytest

from xco import validate_routes
from xco.routing import TimeWindowInstance, tsp, vrp, vrptw


@pytest.mark.parametrize(
    ("constructor", "expected"),
    [
        (
            tsp.TSP,
            [
                3.58420480,
                2.46839138,
                3,
                4,
                0.63520284,
                2.42648794,
                1.79589695,
                -0.99739551,
                0.23378396,
                0,
                1,
                0.3,
            ],
        ),
        (
            tsp.TSPInsertion,
            [
                5.24696598,
                5.21739192,
                2,
                3.66446770,
                0.91914103,
                2.72071544,
                1.99673929,
                1.79589695,
                3.33902108,
                2,
                1,
                0.4,
            ],
        ),
        (
            vrp.CVRP,
            [
                4.83775300,
                4.71768907,
                1,
                1.43389774,
                1.61120931,
                2.50753229,
                1.14063911,
                2.00497723,
                2.50753229,
                2,
                2.50753229,
                0,
                0.1,
                0.85,
                1,
                0.76910231,
                8.4,
                0.3,
                0.17731157,
                0,
                3,
                -2.18970802,
            ],
        ),
        (
            vrp.CVRPMerge,
            [
                4.30534608,
                2.72455254,
                0,
                0,
                0.26034496,
                1.68630346,
                5.99164954,
                1.31335907,
                0.75,
                0.35,
                2,
                3,
                0.11581979,
                0,
                2 / 9,
                0.35625,
            ],
        ),
        (
            vrptw.CVRPTW,
            [
                7.45550711,
                6.46483203,
                0,
                0,
                0,
                3.03746410,
                2.22920186,
                0,
                3.72775356,
                0,
                3.72775356,
                1,
                0.45,
                0.45,
                0,
                0,
                8.4,
                0.3,
                0,
                4.29488491,
                0,
                4.29488491,
                0.26849549,
                0.30952658,
                0,
                0.12807268,
                0.44638414,
                0.04103110,
            ],
        ),
    ],
)
def test_reference_concept_vector(constructor, expected):
    """Match the original XCO first candidate after taking the first action twice."""
    problem = constructor(n=10)
    inst = problem.sample(np.random.default_rng(42))
    state = problem.initial(inst)
    for _ in range(2):
        state = problem.step(inst, state, problem.actions(inst, state)[0])
    actions = problem.actions(inst, state)
    concepts = problem.concepts(inst, state, actions)
    assert concepts.shape == (len(actions), len(problem.concept_names))
    np.testing.assert_allclose(concepts[0], expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "constructor", [tsp.TSP, tsp.TSPInsertion, vrp.CVRP, vrp.CVRPMerge, vrptw.CVRPTW]
)
def test_expert_actions_reconstruct_solution(constructor):
    rng = np.random.default_rng(12)
    problem = constructor(n=20)
    inst = problem.sample(rng)
    state = problem.initial(inst)
    assert problem.starts(inst)[0] == state
    expert = problem.baseline(inst)
    while len(actions := problem.actions(inst, state)):
        mask = problem.expert_mask(inst, state, actions, expert)
        action = actions[rng.choice(np.flatnonzero(mask))]
        state = problem.step(inst, state, action)
        if isinstance(state, vrptw.Routes):
            for route, (starts, shifts) in zip(state, state.schedules, strict=True):
                expected_starts, expected_shifts = problem.schedule(inst, route)
                np.testing.assert_allclose(starts, expected_starts)
                np.testing.assert_allclose(shifts, expected_shifts)
    assert problem.cost(inst, state) == pytest.approx(problem.cost(inst, expert))
    assert problem.concepts(inst, state, actions).shape == (0, len(problem.concept_names))


def test_hull_handles_collinear_and_coincident_cities():
    inst = tsp.instance([[0, 1], [1, 1], [2, 1], [0, 1]])
    assert inst.hull.tolist() == [True, False, True, True]
    for n in (2, 4):
        inst = tsp.instance(np.zeros((n, 2)))
        problem = tsp.TSPInsertion(n)
        for state in problem.starts(inst):
            assert len(set(state)) == 2
            assert np.isfinite(problem.concepts(inst, state, problem.actions(inst, state))).all()


@pytest.mark.parametrize("constructor", [vrp.CVRP, vrp.CVRPMerge])
def test_fractional_capacity_and_coincident_customers(constructor):
    inst = vrp.instance(np.zeros((4, 2)), [0, 0.25, 0.5, 0.5], 0.75)
    problem = constructor()
    for state in problem.starts(inst):
        while len(actions := problem.actions(inst, state)):
            assert np.isfinite(problem.concepts(inst, state, actions)).all()
            state = problem.step(inst, state, actions[0])
        assert sorted(k for route in state for k in route) == [1, 2, 3]
        assert all(inst.demand[route].sum() <= inst.Q for route in state)
    decimal = vrp.instance([[0, 0], [1, 0], [2, 0]], [0, 0.1, 0.2], 0.3)
    assert len(problem.baseline(decimal)) == 1
    with pytest.raises(ValueError, match="exceeds"):
        vrp.instance([[0, 0], [1, 0]], [0, 0.8], 0.75)


def test_merge_has_a_start_when_no_pair_fits():
    problem = vrp.CVRPMerge()
    inst = vrp.instance([[0, 0], [1, 0], [0, 1]], [0, 2, 2], 3)
    assert problem.starts(inst) == [[[1], [2]]]
    assert problem.actions(inst, problem.initial(inst)).shape == (0, 2)


def test_skipping_unused_columns_preserves_selected_concepts():
    problem = vrp.CVRP()
    inst = problem.sample(np.random.default_rng(8))
    state = problem.initial(inst)
    selected = {"delta", "tour_dist", "crossings", "potential"}
    keep = [problem.concept_names.index(c) for c in selected]
    skip = [problem.concept_names.index(c) for c in ("follow_gain", "contested")]
    while len(actions := problem.actions(inst, state)):
        problem.need = None
        full = problem.concepts(inst, state, actions)
        problem.need = selected
        partial = problem.concepts(inst, state, actions)
        np.testing.assert_array_equal(partial[:, keep], full[:, keep])
        assert not partial[:, skip].any()
        state = problem.step(inst, state, actions[0])


def test_time_windows_respect_depot_hours_and_service():
    base = vrp.instance([[0, 0], [1, 0], [0, 1]], [0, 1, 1], 2)
    inst = TimeWindowInstance(*base, np.array([3, 0, 0]), np.array([7, 6, 6]), np.array([1, 1, 1]))
    problem = vrptw.CVRPTW()
    state = problem.initial(inst)
    assert problem.actions(inst, state).tolist() == [[2, 1, 0]]
    assert validate_routes(inst, problem.baseline(inst)) == 4.0
    with pytest.raises(ValueError, match="feasible"):
        problem.initial(inst._replace(due=np.array([6.9, 6, 6])))
