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
from .time_insertion import CVRPTWEmpty
from .tsp import TSP, TSPImpact, TSPInsertion
from .vrp import CVRP, CVRPMerge
from .vrptw import CVRPTW

CONSTRUCTIONS = {
    "tsp": TSPInsertion,
    "tsp_impact": TSPImpact,
    "tsp_append": TSP,
    "cvrp": CVRP,
    "cvrp_empty": CVRPEmpty,
    "cvrp_merge": CVRPMerge,
    "cvrptw": CVRPTW,
    "cvrptw_empty": CVRPTWEmpty,
}

__all__ = [
    "CONSTRUCTIONS",
    "CVRP",
    "CVRPTW",
    "TSP",
    "CVRPEmpty",
    "CVRPInstance",
    "CVRPMerge",
    "CVRPTWEmpty",
    "Instance",
    "TSPImpact",
    "TSPInsertion",
    "TSPInstance",
    "TimeWindowInstance",
    "load_instance",
    "make_instance",
]
