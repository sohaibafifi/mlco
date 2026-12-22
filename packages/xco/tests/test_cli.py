"""Exercise the same train, solve and benchmark entry point as the installed wheel."""

import json

import pytest

from xco import load_rule, solve, train
from xco.cli import main


def test_commands_share_a_portable_rule(tmp_path, capsys):
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps({"problem": "tsp", "coords": [[0, 0], [1, 0], [1, 1], [0, 1], [0.2, 0.5]]})
    )
    output = str(tmp_path / "rules" / "linear.json")
    main(
        [
            "train",
            "--problem",
            "tsp",
            "--concepts",
            "delta",
            "regret",
            "--size",
            "5",
            "--instances",
            "4",
            "--iters",
            "1",
            "--out",
            output,
        ]
    )
    assert "logit" in capsys.readouterr().out
    rule = load_rule(output)
    assert rule.names == ["delta", "regret"]
    expected = solve(path, rule)
    main(["solve", str(path), "--rule", output, "--explain"])
    result = json.loads(capsys.readouterr().out)
    assert result["routes"] == expected.routes
    assert result["objective"] == expected.objective
    assert len(result["explanations"]) == 3
    main(["benchmark", str(path), str(path), "--rule", output])
    benchmark = json.loads(capsys.readouterr().out)
    assert len(benchmark["cases"]) == 2
    assert benchmark["mean_objective"] == expected.objective


def test_bad_concept_is_a_cli_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "train",
                "--problem",
                "cvrp",
                "--concepts",
                "absent",
                "--out",
                str(tmp_path / "bad.json"),
            ]
        )
    assert exc.value.code == 2
    assert "distinct concepts" in capsys.readouterr().err
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.parametrize("optimizer", ["paired-dfo", "cma-es"])
def test_cli_optimizer(tmp_path, optimizer):
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    target = tmp_path / "fit.json"
    main(
        [
            "train",
            "--problem",
            "cvrptw",
            "--optimizer",
            optimizer,
            "--iters",
            "2",
            "--instances",
            "2",
            "--batch",
            "2",
            "--size",
            "6",
            "--out",
            str(target),
        ]
    )
    expected = train("cvrptw", optimizer=optimizer, size=6, instances=2, iters=2, batch=2)
    assert load_rule(target).describe() == expected.describe()
