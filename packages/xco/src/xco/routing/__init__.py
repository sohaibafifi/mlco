"""Routing constructions and their corresponding instance types."""

from .insertion import CVRPEmpty
from .instance import (
    CVRPInstance,
    Instance,
    TimeWindowInstance,
    TSPInstance,
    load_instance,
    make_instance,
)
from .tsp import TSP, TSPInsertion
from .vrp import CVRP, CVRPMerge
from .vrptw import CVRPTW

CONSTRUCTIONS = {
    "tsp": TSPInsertion,
    "tsp_append": TSP,
    "cvrp": CVRP,
    "cvrp_empty": CVRPEmpty,
    "cvrp_merge": CVRPMerge,
    "cvrptw": CVRPTW,
}

__all__ = [
    "CONSTRUCTIONS",
    "CVRP",
    "CVRPTW",
    "TSP",
    "CVRPEmpty",
    "CVRPInstance",
    "CVRPMerge",
    "Instance",
    "TSPInsertion",
    "TSPInstance",
    "TimeWindowInstance",
    "load_instance",
    "make_instance",
]
