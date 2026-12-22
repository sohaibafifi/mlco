"""Synthetic objective, reproducibility, and single-start optimizer checks."""

import numpy as np
import pytest

from xco import CVRP, TSP, XCOPolicy, load_rule, save_rule, train
from xco.optim import OPTIMIZERS, cma_mean, paired_dfo
from xco.train import _loss, _paired_gap


def test_fleet_priority_and_ties():
    rows = np.array([[1.0, 1000.0], [2, 1], [2, 3], [2, 3]])
    loss = _loss(rows)
    assert loss[0] < loss[1] < loss[2] == loss[3]
    assert (_paired_gap(rows[:-1], rows[1:]) == [1, 0.5, 0]).all()
    assert (_paired_gap(rows[1:], rows[:-1]) == [-1, -0.5, 0]).all()


def test_paired_opposites_and_descent():
    def fit(flat):
        def loss(plus, minus):
            np.testing.assert_array_equal(plus, -minus)
            if flat:
                return np.zeros(len(plus))
            return minus[:, 0] - plus[:, 0]

        return paired_dfo(
            loss,
            steps=1,
            batch=8,
            rng=np.random.default_rng(42),
            leaves=1,
            vocabulary=2,
            columns=[1],
        )

    assert fit(True)[0] == 0
    assert fit(False)[0] < 0


def test_cma_flat_batches_do_not_drift_or_reseed_numpy():
    pytest.importorskip("cma")
    before = np.random.get_state()
    mean = cma_mean(
        lambda _, points: np.ones(len(points)),
        dimension=1,
        steps=3,
        sigma=0.1,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(mean, [0.0])
    for a, b in zip(before, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("construction", ["tsp", "tsp_append", "cvrp", "cvrp_merge", "cvrptw"])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_matched_instances_and_round_trip(monkeypatch, tmp_path, construction, optimizer):
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    seen = []
    original = XCOPolicy.solve

    def record(self, inst, *, starts):
        assert starts == 1
        seen.append(inst)
        return original(self, inst, starts=starts)

    monkeypatch.setattr(XCOPolicy, "solve", record)
    for cls in (CVRP, TSP):
        monkeypatch.setattr(cls, "starts", lambda *a: pytest.fail("must not enumerate starts"))
    model = train(construction, optimizer=optimizer, instances=2, size=6, batch=2, iters=2, seed=0)
    if optimizer == "paired-dfo":
        assert len(seen) == 8
        assert all(seen[i] is seen[i + 1] for i in range(0, len(seen), 2))
        assert len({id(x) for x in seen}) == 4
    else:
        assert len(seen) == 64
        assert all(inst is seen[i // 32 * 32 + i % 2] for i, inst in enumerate(seen))
        assert len({id(x) for x in seen}) == 4
    path = tmp_path / "rule.json"
    save_rule(path, construction, model)
    restored = load_rule(path)
    assert not restored.probability
    np.testing.assert_array_equal(restored.leaves[0].weights, model.leaves[0].weights)


@pytest.mark.parametrize("bad", [{"optimizer": "other"}, {"batch": 0}, {"iters": 0}])
def test_invalid_fit(bad):
    with pytest.raises(ValueError):
        train("tsp", **bad)
