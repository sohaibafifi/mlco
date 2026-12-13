"""One benchmark session can reuse weights, but never a previous problem state."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from neuro_co.core.factory import make_env, make_model
from neuro_co.problems import RoutingInstance, SolveResult, SolveStatus, solve
from neuro_co.problems.solve import PreparedNeuralSolver


def _torch_checkpoint(path: Path) -> Path:
    arch: dict[str, Any] = dict(backbone="am", hidden_dim=8, num_layers=1, num_heads=2)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = make_model(make_env("cvrp", size=3, capacity=4), **arch)
    torch.save({"model": model.state_dict(), "arch": arch}, path)
    return path


def _jax_checkpoint(path: Path) -> Path:
    jax = pytest.importorskip("jax")
    from neuro_co.core.jax_backend.am import JaxAttentionModel
    from neuro_co.core.jax_backend.pomo import JaxPOMO
    from neuro_co.core.jax_backend.train import Config, save_checkpoint

    env = make_env("cvrp", backend="jax", size=3, capacity=4)
    model = JaxAttentionModel(in_dim=3, hidden_dim=8, num_layers=1, num_heads=2)
    algo = JaxPOMO(model, env, n_starts=2)
    save_checkpoint(
        path,
        algo.init(jax.random.key(42)),
        jax.random.key(1),
        0,
        Config(problem="cvrp", size=3, n_starts=2, hidden_dim=8, num_layers=1, num_heads=2),
    )
    return path


def _case() -> RoutingInstance:
    return RoutingInstance(
        "cvrp",
        np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
        demand=np.array([0, 2, 2, 2]),
        capacity=4,
    )


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_warm_decodes_match_single_solves_with_one_load(tmp_path, monkeypatch, backend):
    checkpoint = (
        _torch_checkpoint(tmp_path / "model.pt")
        if backend == "torch"
        else _jax_checkpoint(tmp_path / "model.npz")
    )
    first = _case()
    second = replace(
        first, coords=first.coords * 3, demand=np.array([0, 4, 4, 4]), node_ids=(8, 3, 5, 6)
    )
    expected = [
        solve(case, checkpoint=checkpoint, backend=backend, seed=i)
        for i, case in enumerate((first, second))
    ]
    compiled = []
    if backend == "torch":
        loader = Mock(wraps=torch.load)
        monkeypatch.setattr(torch, "load", loader)
    else:
        import jax

        from neuro_co.core.jax_backend import train

        loader = Mock(wraps=train.load_checkpoint)
        monkeypatch.setattr(train, "load_checkpoint", loader)
        jit = jax.jit

        def record_jit(function, *args, **kwargs):
            if getattr(function, "__name__", "") == "greedy_rollout_actions":
                compiled.append(function)
            return jit(function, *args, **kwargs)

        monkeypatch.setattr(jax, "jit", record_jit)

    session = PreparedNeuralSolver(checkpoint, backend=backend, device="cpu")
    assert not session.is_warm(first)
    loader.assert_not_called()
    actual = [session(first, seed=0)]
    assert session.is_warm(second)
    actual.append(session(second, seed=1))
    loader.assert_called_once()
    if backend == "jax":
        assert len(compiled) == 1
    assert actual[1].objective != actual[0].objective
    for reference, result in zip(expected, actual, strict=True):
        assert result.status == SolveStatus.FEASIBLE
        assert result.validation is not None and result.validation.feasible
        assert replace(result, runtime_s=reference.runtime_s) == reference


def test_reprepare_after_shape_or_capacity_change_and_no_global_cache(tmp_path, monkeypatch):
    checkpoint = _torch_checkpoint(tmp_path / "model.pt")
    loader = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", loader)
    session = PreparedNeuralSolver(checkpoint, backend="torch", device="cpu")
    case = _case()
    smaller = replace(case, coords=case.coords[:3], demand=np.array([0, 2, 2]), node_ids=None)
    for i, current in enumerate((case, replace(case, capacity=2), case, smaller), 1):
        assert not session.is_warm(current)
        assert session(current, seed=3).feasible
        assert loader.call_count == i
    assert solve(smaller, checkpoint=checkpoint).feasible
    assert loader.call_count == 5
    checkpoint.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        session(case, seed=3)


def test_infeasibility_and_invalid_inputs_do_not_load_weights(tmp_path):
    session = PreparedNeuralSolver(tmp_path / "missing.pt", backend="torch", device="cpu")
    case = _case()
    assert session(replace(case, capacity=1), seed=11).status == SolveStatus.INFEASIBLE
    assert not session.is_warm(case)
    with pytest.raises(ValueError, match="seed"):
        session(case, seed=-1)
    with pytest.raises(ValueError, match="explicit"):
        session(
            replace(case, distance_convention="explicit", cost_matrix=case.distance_matrix()),
            seed=0,
        )


def test_classical_windows_forward_seed(monkeypatch):
    import neuro_co.problems as problems

    adapter = Mock(return_value=SolveResult("cvrptw", "cpsat", SolveStatus.UNKNOWN))
    monkeypatch.setattr(problems, "get_solver", lambda *args: adapter)
    data = replace(
        _case(),
        problem="cvrptw",
        distance_convention="euc_2d",
        time_windows=np.array([[0, 20]] * 4),
    )
    result = solve(data, method="cpsat", seed=9)
    assert adapter.call_args.kwargs["seed"] == result.metadata["seed"] == 9
