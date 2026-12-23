"""Portable C++ inference, independent Python replay and controls."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import xco
from packages.xco.paper import controls, panels, study
from packages.xco.paper.__main__ import main
from xco import native
from xco.routing import CVRPInstance
from xco.tree_data import TASKS

cpp = pytest.importorskip("_xco_native")
EXAMPLES = Path(__file__).parents[1] / "examples"


def _rule(problem, names, weights) -> dict:
    return dict(
        schema="neuro-co-xco/v1",
        construction=TASKS[problem].construction,
        concepts=names,
        scoring="logit",
        root=dict(mean=[0] * len(names), scale=[1] * len(names), weights=weights, bias=0),
    )


@pytest.mark.parametrize(
    "stem,name",
    [("cvrp50", f"{width}-seed6") for width in (20, 21)]
    + [("vrptw50", f"39-{opt}-seed6") for opt in ("dfo", "cma")],
)
def test_archive_replay(stem, name):
    path = EXAMPLES / f"{stem}.json"
    rule = EXAMPLES / f"{stem}-{name}.json"
    ref = xco.solve(path, rule, explain=True)
    assert xco.solve(path, rule, backend="native", explain=True) == ref
    result = native.load_rule(rule).solve(cpp.Instance.from_json(path.read_bytes()))
    assert result.routes == ref.routes
    assert result.objective == pytest.approx(ref.objective, abs=1e-10)


@pytest.mark.parametrize("problem,n", [("tsp", 71), ("cvrp", 103), ("vrptw", 203)])
def test_variable_size_with_all_concepts(problem, n):
    sample = {"tsp": xco.TSPInsertion, "cvrp": xco.CVRP, "vrptw": xco.CVRPTW}[problem]
    rng = np.random.default_rng(42)
    instance = sample(n).sample(rng)
    names = list(reversed(TASKS[problem].names))
    data = _rule(problem, names, rng.normal(size=len(names)).tolist())
    rule = xco.Rule.from_json(json.dumps(data))
    assert xco.solve(instance, rule, backend="native") == xco.solve(instance, rule)


@pytest.mark.parametrize("problem", controls.CONTROLS)
def test_native_controls(problem):
    for case in panels.synthetic(problem, 1):
        data = native.prepare(case.instance)
        for method in controls.CONTROLS[problem]:
            ref = study.baseline(method, case)
            result = data.baseline(method, case.limit or 0)
            assert result.routes == ref.routes
            assert result.objective == pytest.approx(ref.objective, abs=1e-10)


def test_rounded_distances_and_deterministic_ties():
    xy = np.random.default_rng(123).integers(0, 20, (35, 2)).tolist()
    case: dict = dict(problem="tsp", coords=xy, distance_convention="euc_2d")
    rule = _rule("tsp", ["edge_rank", "delta", "on_hull"], [-1, -1, 0.12])
    loaded = xco.Rule.from_json(json.dumps(rule))
    result = xco.solve(case, loaded, backend="native", explain=True)
    assert len(result.explanations or []) == len(xy) - 2
    raw = cpp.Instance.from_json(json.dumps(case))
    assert native.load_rule(loaded).solve(raw).routes == result.routes
    case.update(problem="cvrp", demand=[0] + [1] * 34, capacity=5)
    cvrp = xco.load_instance(case)
    assert isinstance(cvrp, CVRPInstance)
    for method in ("cw", "generalized"):
        control = native.prepare(cvrp).baseline(method)
        assert control.routes == controls.savings(
            cvrp, generalized=method == "generalized", stable=True
        )


def test_explicit_matrix_fractional_capacity_and_affine_tree():
    case = dict(
        problem="cvrp",
        coords=[[0, 0]] * 4,
        capacity=0.3,
        demand=[0, 0.1, 0.2, 0.3],
        distance_convention="explicit",
        cost_matrix=[[0, 1, 3, 2], [1, 0, 2, 4], [3, 2, 0, 5], [2, 4, 5, 0]],
    )
    data = _rule("cvrp", ["load_after", "delta"], [1, -1])
    data["root"] = dict(
        concept="load_after",
        threshold=0.5,
        left=data["root"],
        right=dict(mean=[1, 3], scale=[2, 4], weights=[1, -3], bias=-2),
    )
    data["scoring"] = "probability"
    rule = xco.Rule.from_json(json.dumps(data))
    ref = xco.solve(case, rule)
    parsed = cpp.Instance.from_json(json.dumps(case))
    assert native.load_rule(rule).solve(parsed).routes == ref.routes
    assert xco.solve(case, rule, backend="native") == ref


def test_bad_native_input_cannot_fall_back_to_python():
    for patch in [
        dict(schema="other"),
        dict(scoring="other"),
        dict(concepts=["unknown"]),
        dict(construction="cvrp_merge"),
        dict(concepts=["delta", "delta"]),
        dict(root={"mean": [0], "scale": [0], "weights": [1], "bias": 0}),
    ]:
        data = _rule("tsp", ["delta"], [-1])
        data.update(patch)
        with pytest.raises(ValueError):
            cpp.Rule.from_json(json.dumps(data))
    with pytest.raises(ValueError):
        cpp.Instance.from_json('{"problem":"tsp","coords":[[0,0],[1]]}')
    with pytest.raises(ValueError, match="single-customer"):
        cpp.Instance.from_json(
            json.dumps(
                dict(
                    problem="cvrptw",
                    coords=[[0, 0], [2, 2]],
                    capacity=2,
                    demand=[0, 1],
                    time_windows=[[0, 3], [0, 2]],
                )
            )
        )
    x = native.prepare(xco.load_instance(EXAMPLES / "cvrp50.json"))
    with pytest.raises(ValueError, match="does not match"):
        native.load_rule(EXAMPLES / "vrptw50-39-dfo-seed6.json").solve(x)
    with pytest.raises(ValueError, match="Unsupported control"):
        x.baseline("regret3")


def test_paper_native_does_not_time_python_construction(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unexpected Python inference")

    monkeypatch.setattr(study, "baseline", fail)
    monkeypatch.setattr(xco, "solve", fail)
    args = [
        "smoke",
        "--backend",
        "native",
        "--optimizer",
        "paired-dfo",
        "--synthetic-only",
        "--problems",
        "tsp",
        "--out",
        str(tmp_path),
    ]
    main(args)
    manifest = json.loads((tmp_path / "tsp/manifest.json").read_text())
    assert manifest["plan"]["inference_backend"] == "native"
    assert "native inference" in (tmp_path / "RESULTS.md").read_text()
    args[2] = "python"
    with pytest.raises(SystemExit):
        main([*args, "--stage", "infer"])


def test_installed_standalone_solver():
    exe = shutil.which("xco-native")
    if not exe:
        pytest.skip("Standalone executable not on PATH")
    path = EXAMPLES / "cvrp50.json"
    rule = EXAMPLES / "cvrp50-21-seed6.json"
    got = json.loads(subprocess.check_output([exe, path, "--rule", rule]))
    assert got["routes"] == xco.solve(path, rule).routes
    control = json.loads(subprocess.check_output([exe, path, "--baseline", "generalized"]))
    assert (
        control["routes"] == native.prepare(xco.load_instance(path)).baseline("generalized").routes
    )
