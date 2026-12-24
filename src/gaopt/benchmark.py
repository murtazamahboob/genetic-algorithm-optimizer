"""Seeded ground-truth benchmark.

Every check compares the GA against an exact oracle (brute force /
dynamic programming) or a hand-computed answer, on fictional data.
Passing proves the operators and bookkeeping are correct on these
instances — not that a GA is the right tool for any real problem.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ga import GAConfig, run_ga_knapsack, run_ga_tsp
from .problems import (
    demo_knapsack_instance,
    demo_tsp_instance,
    line_tsp_instance,
    tiny_knapsack_instance,
)
from .report import optimality_gap


@dataclass(frozen=True)
class BenchmarkCheck:
    name: str
    passed: bool
    detail: str


def run_benchmark() -> list[BenchmarkCheck]:
    checks: list[BenchmarkCheck] = []

    # Hand-computed TSP optimum: 5 cities on a line, optimum 80.
    line = line_tsp_instance()
    _, line_opt = line.brute_force_optimum()
    checks.append(
        BenchmarkCheck(
            "line-5 brute-force optimum is 80",
            line_opt == 80.0,
            f"optimum={line_opt}",
        )
    )

    # Hand-computed knapsack optimum: B+C, value 15, weight 9.
    tiny = tiny_knapsack_instance()
    bits, weight, value = tiny.dp_optimum()
    checks.append(
        BenchmarkCheck(
            "tiny-3 DP optimum is B+C (value 15, weight 9)",
            bits == [0, 1, 1] and value == 15 and weight == 9,
            f"bits={bits} value={value} weight={weight}",
        )
    )

    # Demo TSP: GA must beat random search at the same budget, and
    # never report a length below the brute-force optimum.
    tsp = demo_tsp_instance()
    _, tsp_opt = tsp.brute_force_optimum()
    cfg = GAConfig()
    ga = run_ga_tsp(tsp, cfg)
    _, random_len = tsp.random_search(ga.evaluations, seed=99)
    checks.append(
        BenchmarkCheck(
            "demo TSP: GA beats random search at equal evaluations",
            ga.best_fitness < random_len,
            f"ga={ga.best_fitness:.2f} random={random_len:.2f} evals={ga.evaluations}",
        )
    )
    checks.append(
        BenchmarkCheck(
            "demo TSP: GA length >= brute-force optimum (no impossible tour)",
            ga.best_fitness >= tsp_opt - 1e-9,
            f"ga={ga.best_fitness:.2f} optimum={tsp_opt:.2f} "
            f"gap={optimality_gap(ga.best_fitness, tsp_opt, maximize=False):.2f}%",
        )
    )
    checks.append(
        BenchmarkCheck(
            "demo TSP: best is a valid permutation",
            sorted(ga.best) == list(range(tsp.n)),
            f"tour={ga.best}",
        )
    )

    # Determinism: same seed, same run, bit for bit.
    ga2 = run_ga_tsp(tsp, cfg)
    checks.append(
        BenchmarkCheck(
            "demo TSP: seeded run is reproducible",
            ga.best == ga2.best and ga.history == ga2.history,
            f"best={ga.best_fitness:.2f} again={ga2.best_fitness:.2f}",
        )
    )

    # Demo knapsack: GA feasible, beats random, never above DP optimum.
    pack = demo_knapsack_instance()
    _, _, pack_opt = pack.dp_optimum()
    kga = run_ga_knapsack(pack, cfg)
    _, _, random_value = pack.random_search(kga.evaluations, seed=99)
    checks.append(
        BenchmarkCheck(
            "demo knapsack: GA beats random search at equal evaluations",
            kga.best_fitness > random_value,
            f"ga={kga.best_fitness:.0f} random={random_value} evals={kga.evaluations}",
        )
    )
    checks.append(
        BenchmarkCheck(
            "demo knapsack: GA value <= DP optimum and selection feasible",
            kga.best_fitness <= pack_opt and pack.is_feasible(kga.best),
            f"ga={kga.best_fitness:.0f} optimum={pack_opt} "
            f"gap={optimality_gap(kga.best_fitness, float(pack_opt), maximize=True):.2f}%",
        )
    )
    kga2 = run_ga_knapsack(pack, cfg)
    checks.append(
        BenchmarkCheck(
            "demo knapsack: seeded run is reproducible",
            kga.best == kga2.best and kga.history == kga2.history,
            f"best={kga.best_fitness:.0f} again={kga2.best_fitness:.0f}",
        )
    )
    return checks


def benchmark_report() -> str:
    checks = run_benchmark()
    lines = ["Genetic Algorithm Optimizer benchmark (fictional data only)", ""]
    for check in checks:
        lines.append(f"[{'PASS' if check.passed else 'FAIL'}] {check.name}")
        lines.append(f"       {check.detail}")
    passed = sum(1 for c in checks if c.passed)
    lines.append("")
    lines.append(f"{passed}/{len(checks)} checks passed")
    return "\n".join(lines)
