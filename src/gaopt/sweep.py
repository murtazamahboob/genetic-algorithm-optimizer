"""One-at-a-time parameter sweep on the demo TSP instance.

Each row changes exactly one knob from the default config (same seed),
so differences are attributable to that knob on this fictional
instance — a statement about this seeded run, not a universal law.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .ga import GAConfig, run_ga_tsp
from .problems import TSPInstance


@dataclass(frozen=True)
class SweepRow:
    knob: str
    value: object
    best_length: float
    evaluations: int


def sweep_tsp(instance: TSPInstance, base: GAConfig | None = None) -> list[SweepRow]:
    base = base or GAConfig(population_size=40, generations=40)
    rows: list[SweepRow] = []

    def add(knob: str, value: object, cfg: GAConfig) -> None:
        result = run_ga_tsp(instance, cfg)
        rows.append(
            SweepRow(
                knob=knob,
                value=value,
                best_length=result.best_fitness,
                evaluations=result.evaluations,
            )
        )

    add("default", "pop40/gen40/t3/m0.2", base)
    for pop in (20, 80):
        add("population_size", pop, replace(base, population_size=pop))
    for mut in (0.05, 0.4):
        add("mutation_rate", mut, replace(base, mutation_rate=mut))
    for tourney in (2, 5):
        add("tournament_size", tourney, replace(base, tournament_size=tourney))
    return rows
