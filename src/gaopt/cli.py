"""Command-line interface: gaop demo | benchmark | sweep | tsp | knapsack."""

from __future__ import annotations

import argparse
import pathlib

from .benchmark import benchmark_report
from .ga import GAConfig, run_ga_knapsack, run_ga_tsp
from .problems import demo_knapsack_instance, demo_tsp_instance, sweep_tsp_instance
from .report import (
    fitness_curve_svg,
    fitness_curve_text,
    knapsack_result_line,
    sweep_table,
    tsp_result_line,
)
from .sweep import sweep_tsp


def demo_report(write_outputs: bool = True) -> str:
    tsp = demo_tsp_instance()
    _, tsp_opt = tsp.brute_force_optimum()
    cfg = GAConfig()
    ga = run_ga_tsp(tsp, cfg)
    _, random_len = tsp.random_search(ga.evaluations, seed=99)

    pack = demo_knapsack_instance()
    _, _, pack_opt = pack.dp_optimum()
    kga = run_ga_knapsack(pack, cfg)
    _, _, random_value = pack.random_search(kga.evaluations, seed=99)

    lines = [
        "Genetic Algorithm Optimizer demo (fictional data only)",
        "",
        f"TSP instance {tsp.name}: {tsp.n} fictional cities",
        tsp_result_line("  GA    ", ga, tsp_opt),
        f"  random: best length {random_len:.2f} (same {ga.evaluations} evaluations)",
        f"  best tour: {ga.best}",
        "",
        f"Knapsack instance {pack.name}: {pack.n} fictional items, capacity {pack.capacity}",
        knapsack_result_line("  GA    ", kga, float(pack_opt)),
        f"  random: best value {random_value} (same {kga.evaluations} evaluations)",
        f"  chosen items: {[pack.items[i].name for i, b in enumerate(kga.best) if b]}",
        "",
        "TSP fitness curve (best length per generation):",
        fitness_curve_text(ga.history),
    ]
    if write_outputs:
        out = pathlib.Path("outputs")
        out.mkdir(exist_ok=True)
        (out / "demo_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "tsp_fitness.svg").write_text(
            fitness_curve_svg(ga.history, "TSP best length per generation"),
            encoding="utf-8",
        )
        (out / "knapsack_fitness.svg").write_text(
            fitness_curve_svg(kga.history, "Knapsack best value per generation"),
            encoding="utf-8",
        )
        lines.append("")
        lines.append("Wrote outputs/demo_report.txt, outputs/tsp_fitness.svg, outputs/knapsack_fitness.svg")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gaop", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run the TSP + knapsack demo")
    sub.add_parser("benchmark", help="run the seeded ground-truth benchmark")
    sub.add_parser("sweep", help="one-at-a-time parameter sweep on the demo TSP")
    sub.add_parser("tsp", help="GA on the demo TSP instance only")
    sub.add_parser("knapsack", help="GA on the demo knapsack instance only")
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(demo_report())
    elif args.command == "benchmark":
        print(benchmark_report())
    elif args.command == "sweep":
        print("Parameter sweep on sweep-cities-12 (12 fictional cities, no optimum claimed):")
        print(sweep_table(sweep_tsp(sweep_tsp_instance())))
    elif args.command == "tsp":
        tsp = demo_tsp_instance()
        _, opt = tsp.brute_force_optimum()
        print(tsp_result_line("GA", run_ga_tsp(tsp, GAConfig()), opt))
    elif args.command == "knapsack":
        pack = demo_knapsack_instance()
        _, _, opt = pack.dp_optimum()
        print(knapsack_result_line("GA", run_ga_knapsack(pack, GAConfig()), float(opt)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
