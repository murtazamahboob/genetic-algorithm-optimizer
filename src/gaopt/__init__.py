"""Genetic algorithm optimizer from scratch (stdlib only, offline)."""

from .ga import (
    GAConfig,
    GAResult,
    bitflip_mutation,
    order_crossover,
    repair_knapsack,
    run_ga_knapsack,
    run_ga_tsp,
    swap_mutation,
    tournament_select,
    uniform_crossover,
)
from .problems import (
    KnapsackInstance,
    KnapsackItem,
    TSPInstance,
    demo_knapsack_instance,
    demo_tsp_instance,
    line_tsp_instance,
    sweep_tsp_instance,
    tiny_knapsack_instance,
)

__all__ = [
    "GAConfig",
    "GAResult",
    "KnapsackInstance",
    "KnapsackItem",
    "TSPInstance",
    "bitflip_mutation",
    "demo_knapsack_instance",
    "demo_tsp_instance",
    "line_tsp_instance",
    "order_crossover",
    "repair_knapsack",
    "run_ga_knapsack",
    "run_ga_tsp",
    "swap_mutation",
    "sweep_tsp_instance",
    "tiny_knapsack_instance",
    "tournament_select",
    "uniform_crossover",
]
