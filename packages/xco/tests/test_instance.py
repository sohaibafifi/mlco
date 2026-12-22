"""Independent checks of the instance contract and customer-only route format."""

import pytest

from xco import load_instance, make_instance, validate_routes


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"problem": "tsp", "coords": [[0, 0]]},
        {"problem": "tsp", "coords": [[0, 0], [1, float("nan")]]},
        {"problem": "tsp", "coords": [[0, 0], [1, 1]], "capacity": 2},
        {"problem": "cvrp", "coords": [[0, 0], [1, 1]], "capacity": 2, "demand": [1, 1]},
        {
            "problem": "cvrptw",
            "coords": [[0, 0], [1, 1]],
            "capacity": 2,
            "demand": [0, 1],
            "time_windows": [[0, 10], [3, 2]],
        },
        {
            "problem": "tsp",
            "coords": [[0, 0], [1, 1]],
            "distance_convention": "explicit",
            "cost_matrix": [[0, 1], [2, 0]],
        },
    ],
)
def test_invalid_instance(data):
    with pytest.raises(ValueError):
        load_instance(data)


def test_explicit_costs_include_both_depot_legs():
    instance = make_instance(
        "tsp",
        [[0, 0], [1, 0], [1, 1]],
        distance_convention="explicit",
        cost_matrix=[[0, 2, 4], [2, 0, 3], [4, 3, 0]],
    )
    assert validate_routes(instance, [[1, 2]]) == 9.0
    with pytest.raises(ValueError, match="single"):
        validate_routes(instance, [[1], [2]])


def test_check_catches_coverage_and_capacity():
    instance = make_instance("cvrp", [[0, 0], [0, 1], [1, 0]], demand=[0, 1, 1], capacity=1)
    assert validate_routes(instance, [[1], [2]]) == 4.0
    with pytest.raises(ValueError, match="capacity"):
        validate_routes(instance, [[1, 2]])
    with pytest.raises(ValueError, match="exactly once"):
        validate_routes(instance, [[1], [1]])


def test_return_to_depot_must_meet_its_deadline():
    instance = make_instance(
        "cvrptw",
        [[0, 0], [0, 1]],
        demand=[0, 1],
        capacity=1,
        time_windows=[[0, 3], [2, 3]],
        service_time=[0, 1],
    )
    with pytest.raises(ValueError, match="node 0"):
        validate_routes(instance, [[1]])
