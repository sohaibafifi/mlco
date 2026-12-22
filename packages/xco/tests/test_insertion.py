"""One construction from an empty depot, including the first and last moves."""

from pathlib import Path

import numpy as np
import pytest

from xco import CVRP, CVRPEmpty, Linear, XCOPolicy, load_rule, routing_policy, save_rule, solve
from xco.routing.geometry import distance_scale
from xco.routing.vrp import instance

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_first_move_is_learned_and_serialized(tmp_path):
    case = instance([[0, 0], [1, 0], [4, 0], [3, 0]], [0, 2, 2, 2], 4)
    problem = CVRPEmpty(3, 4)
    assert CVRP(3, 4).initial(case) == [[2]]
    assert problem.initial(case) == [] and problem.starts(case) == [[]]
    actions = problem.actions(case, [])
    assert actions.tolist() == [[1, 0, 0], [2, 0, 0], [3, 0, 0]]
    X = problem.concepts(case, [], actions)
    np.testing.assert_allclose(X[:, 0] * distance_scale(case.D), 2 * case.D[0, 1:])
    assert problem.expert_mask(case, [], actions, [[1], [2, 3]]).all()
    model = Linear.from_weights(["delta"], [-1.0], 0.0, [0.0], [1.0])
    policy = XCOPolicy(problem, model)
    assert problem.step(case, [], actions[policy.score(X).argmax()]) == [[1]]
    path = tmp_path / "rule.json"
    save_rule(path, "cvrp_empty", model)
    restored = routing_policy(case, load_rule(path))
    routes, profile = restored.explain(case)
    assert len(profile) == 3 and restored.solve(case, starts=None) == routes
    assert solve(case, path).routes == routes


def test_future_concepts_use_only_other_customers():
    case = instance([[0, 0], [4, 0], [3, 0], [2, 0]], [0, 2, 2, 2], 5)
    p = CVRPEmpty(3, 5)

    def future(routes, action):
        A = p.actions(case, routes)
        X = p.concepts(case, routes, A)
        return X[A.tolist().index(action), [p.concept_names.index(c) for c in p.future]]

    # Starting with the farthest customer gives both others a free insertion.
    np.testing.assert_allclose(future([], [1, 0, 0]), [0, 1, 0])
    # Inserting 2 leaves one unusable unit. Customer 3 loses a zero-cost insertion
    # and must pay the two depot legs, i.e. four distance units.
    np.testing.assert_allclose(future([[1]], [2, 0, 0]), [4 / distance_scale(case.D), 0, 0.2])
    np.testing.assert_allclose(future([[1, 2]], [3, 1, 0]), [0, 0, 0])
    assert p.concepts(case, [[1, 2], [3]], np.empty((0, 3), int)).shape == (0, len(p.concept_names))


def test_generalized_savings_identity_and_capacity():
    p = CVRPEmpty(5, 6)
    inst = instance([[0, 0], [4, 0], [4, 1], [-3, 0], [-4, 0], [3, 0]], [0, 2, 2, 1, 2, 1], 6)
    radius = inst.D[0]
    scale = distance_scale(inst.D)

    def g(i, j):
        return radius[i] + radius[j] - 1.4 * inst.D[i, j] + 0.4 * abs(radius[i] - radius[j])

    ix = [p.concept_names.index(c) for c in p.savings_features]
    for routes in ([], [[1, 2]], [[1, 2], [4, 5]]):
        actions = p.actions(inst, routes)
        left = set(actions[:, 0])
        X = p.concepts(inst, routes, actions)
        for (k, r, e), row in zip(actions, X, strict=True):
            route = routes[r] if r < len(routes) else []
            u, v = [0, *route, 0][e : e + 2]
            detour, broken, partner = row[ix] * scale
            # Net generalized link gain replaces the old link rather than counting it twice.
            classical = row[p.concept_names.index("saving")] * scale
            assert classical - 0.4 * detour == pytest.approx(g(u, k) + g(k, v) - g(u, v))
            link = max(0, g(u, k), g(k, v))
            assert broken == pytest.approx(max(0, g(u, v) - link))
            spare = inst.Q - inst.demand[route].sum() - inst.demand[k]
            available = [g(k, j) for j in left - {k} if inst.demand[j] <= spare]
            assert partner == pytest.approx(max([0] + [v - link for v in available]))
            if k == 3 and route == [1, 2] and e == 1:
                assert broken > 0 and partner == 0
            if k == 3 and not route and 4 in left:
                assert partner > 0
            if r == len(routes):
                assert detour == broken == 0
        p.need = set(p.savings_features)
        np.testing.assert_array_equal(p.concepts(inst, routes, actions)[:, ix], X[:, ix])
        p.need = {"delta"}
        assert not p.concepts(inst, routes, actions)[:, ix].any()
        p.need = None


def test_partner_concepts_ties_capacity_and_last_customer():
    p = CVRPEmpty(4, 4)
    coords = [[0, 0], [1, 0], [4, 0], [3, 0], [2, 0]]
    case = instance(coords, [0, 2, 2, 2, 2], 4)
    names = [p.concept_names.index(c) for c in p.partner_features]

    def lookup(inst, routes, k, r, e=0):
        A = p.actions(inst, routes)
        X = p.concepts(inst, routes, A)
        return X[A.tolist().index([k, r, e]), names]

    # On a single ray the saving is 2*min(radius). 1 ranks all partners
    # first, while 2 ranks 1 third. Only 3 uniquely prefers 2 (4 has a tie).
    scale = distance_scale(case.D)
    np.testing.assert_allclose(lookup(case, [[1]], 2, 0), [0.5, 2 / scale, 1])
    np.testing.assert_allclose(lookup(case, [[1]], 2, 1), [0, 2 / scale, 0])
    assert lookup(case, [[1]], 4, 0)[1] == 0
    # Only one other unserved customer: the second-best saving is zero.
    np.testing.assert_allclose(lookup(case, [[1, 4]], 2, 1), [0, 6 / scale, 0])
    np.testing.assert_allclose(lookup(case, [[1, 4], [3]], 2, 1), [1, 0, 0])
    # 3 is now too large to share a vehicle with anyone. Recompute the
    # global ranks, not only the remaining-customer regret, for this instance.
    other = instance(coords, [0, 2, 2, 3, 2], 4)
    np.testing.assert_allclose(lookup(other, [[1]], 2, 0), [2 / 3, 4 / scale, 1])
    np.testing.assert_allclose(lookup(other, [[1]], 3, 1), [0, 0, 0])
    p.need = set(p.partner_features)
    np.testing.assert_allclose(lookup(case, [[1]], 2, 0), [0.5, 2 / scale, 1])
    p.need = {"delta"}
    assert not lookup(case, [[1]], 2, 0).any()


def test_nonpositive_pairing_is_not_a_partner():
    p = CVRPEmpty(2, 2)
    case = instance([[0, 0], [-1, 0], [1, 0]], [0, 1, 1], 2)
    for routes in ([], [[1]]):
        X = p.concepts(case, routes, p.actions(case, routes))
        assert not X[:, [p.concept_names.index(n) for n in p.partner_features]].any()


# Transfer panel (seed 15207050), instance 0. Historical final rules, first training seed.
@pytest.mark.parametrize(
    "width, expected",
    [
        (
            20,
            [
                [41, 6, 38, 25, 18, 45, 43, 46, 48],
                [32, 20, 11, 30, 22, 7, 1, 15, 37, 24, 12, 21],
                [40, 23, 47, 49, 8, 16, 36, 4, 26],
                [50, 5, 3, 17, 9, 13],
                [42, 19, 29, 28, 27],
                [2, 14, 10, 33, 34, 39],
                [31, 44, 35],
            ],
        ),
        (
            21,
            [
                [32, 41, 37, 38, 25, 18, 45, 43, 46, 48],
                [9, 17, 12, 24, 6, 30, 3],
                [21, 20, 11, 22, 7, 1, 15, 5, 50, 34],
                [26, 4, 36, 16, 8, 49, 47, 23, 40],
                [19, 29, 28, 13, 27],
                [39, 33, 2, 10, 14, 31],
                [44, 42, 35],
            ],
        ),
    ],
)
def test_archived_single_trajectory(width, expected):
    case = EXAMPLES / "cvrp50.json"
    rule = load_rule(EXAMPLES / f"cvrp50-{width}-seed6.json")
    assert len(rule.leaves) == 7 and len(rule.names) == width
    assert ("gs_mutual" in rule.names) == (width == 21)
    result = solve(case, rule, explain=True)
    assert result.routes == expected == solve(case, rule).routes
    assert result.explanations is not None and len(result.explanations) == 50
