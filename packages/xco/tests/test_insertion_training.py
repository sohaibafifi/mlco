"""Exercise the two training stages and the optional CVRP batch evaluator."""

from pathlib import Path

import numpy as np
import pytest

from xco import insertion, load_instance, load_rule, solve, train_insertion, tree, tree_data
from xco.cli import main
from xco.routing import CVRPInstance

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize(
    "bad",
    [
        {"width": 19},
        {"batch": 0},
        {"updates": 13},
        {"seed": -1},
        {"workers": 129},
        {"optimizer": "invalid"},
    ],
)
def test_invalid_training_parameters(bad):
    with pytest.raises(ValueError):
        train_insertion(**bad)


def test_missing_native_has_install_instructions(monkeypatch, tmp_path, capsys):
    def missing(_):
        raise ModuleNotFoundError("_xco_native")

    monkeypatch.setattr(tree_data, "import_module", missing)
    with pytest.raises(SystemExit) as exc:
        main(["train-insertion", "--out", str(tmp_path / "model.json")])
    assert exc.value.code == 2
    assert "pip install ./packages/xco/native" in capsys.readouterr().err
    assert not (tmp_path / "model.json").exists()


def test_split_without_a_bias_shift_inherits_the_parent():
    weights = np.random.default_rng(42).standard_normal((2, 16))
    parent = tree._extend(
        tree._start(tree_data.TASKS["cvrp"], "full"), list(insertion._SCALES), weights
    )
    child = insertion._split(parent, insertion._Cut(0, 0, 0.5, 0.0))
    rows = np.random.default_rng(8).random((64, 21))
    assert len(parent.leaves) == 2 and len(child.leaves) == 3
    np.testing.assert_allclose(parent.score(rows), child.score(rows), atol=1e-14)
    assert insertion._groups(insertion._pack(child)).tolist() == [0, 0, 1]


@pytest.mark.parametrize("width", [20, 21])
def test_native_matches_greedy_and_validates_tree_indices(width):
    native = pytest.importorskip("_xco_native")
    instance = load_instance(EXAMPLES / "cvrp50.json")
    rule = load_rule(EXAMPLES / f"cvrp50-{width}-seed6.json")
    expected = solve(instance, rule)
    trees = insertion._pack(rule)[None]
    assert isinstance(instance, CVRPInstance)
    distances = instance.D[None]
    demand = instance.demand[None]
    costs, encoded = native.evaluate(distances, demand, 40, trees, 1)
    assert costs[0, 0] == pytest.approx(expected.objective, abs=1e-10)
    flat = [node for trip in expected.routes for node in [*trip, 0]]
    assert encoded[0, 0, : len(flat)].tolist() == flat
    assert not encoded[0, 0, len(flat) :].any()
    trees[0, 0, 2] = 0  # Self-referencing split, never a valid preorder child.
    with pytest.raises(ValueError, match="child"):
        native.evaluate(distances, demand, 40, trees, 1)


@pytest.mark.parametrize("optimizer", ["paired-dfo", "cma-es"])
def test_native_training_cli_round_trip(monkeypatch, tmp_path, optimizer):
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    pytest.importorskip("_xco_native")
    # Keep every learning phase, but reduce split discovery and update budgets for CI.
    monkeypatch.setattr(insertion, "_SPLIT_SAMPLES", 2)
    monkeypatch.setattr(insertion, "_SCREEN_BATCHES", (2, 3))
    exported = tmp_path / "test.json"
    main(
        [
            "train-insertion",
            "--optimizer",
            optimizer,
            "--width",
            "21",
            "--updates",
            "14",
            "--batch",
            "2",
            "--workers",
            "2",
            "--seed",
            "6",
            "--out",
            str(exported),
        ]
    )
    rule = load_rule(exported)
    assert rule.construction == "cvrp_empty" and len(rule.leaves) == 7
    repeated = train_insertion(
        width=21, seed=6, updates=14, batch=2, workers=1, optimizer=optimizer
    )
    np.testing.assert_array_equal(insertion._pack(rule), insertion._pack(repeated))
    assert solve(EXAMPLES / "cvrp50.json", rule).objective > 0
