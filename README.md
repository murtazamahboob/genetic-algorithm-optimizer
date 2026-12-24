# Genetic Algorithm Optimizer — Evolution from Scratch

A genetic algorithm built from scratch in pure Python (standard library
only, no dependencies, no API key, fully offline): tournament selection,
order crossover for permutations, uniform crossover for bitstrings,
swap and bit-flip mutation, elitism, and one seeded RNG driving every
stochastic choice — applied to two fictional problems with **known
optima**, so every result is reported as an honest optimality gap.

Every city and item in this project is **fictional and generated in
code** from fixed seeds. No real places, products, or measurements are
used. The demo and benchmark prove the operators are correct against
exact oracles — that is a statement about the code, not about any
real-world routing or packing problem.

## Why this project is different

- **Optima you can check.** The travelling-salesman instance has 9
  cities, small enough to brute-force exactly (8! = 40,320 tours with
  the first city fixed). The knapsack optimum comes from dynamic
  programming. The GA's answer is always reported next to the exact
  optimum and its percentage gap — and the word "optimal" is only
  printed when the gap is exactly 0.
- **A fair baseline.** Random search gets exactly the same number of
  fitness evaluations as the GA (initial population + one per child,
  elites carried free). On the demo instances the GA reaches the
  optimum on both: TSP length 299.26 vs random search 338.59, and
  knapsack value 194 vs random search 193 — the knapsack margin is
  honestly small, and the report shows it instead of hiding it.
- **Validity by construction.** Order crossover and swap mutation
  cannot produce an invalid tour; knapsack children are repaired
  (drop lowest value/weight items) before evaluation, so no
  infeasible selection is ever scored or reported. The tests check
  both invariants on hundreds of seeded offspring.
- **Reproducible evolution.** One `random.Random(seed)` per run, no
  wall clock anywhere. Same instance + config + seed = identical
  best solution and identical fitness history, verified across two
  fresh virtual environments.
- **A parameter sweep that actually separates settings.** The sweep
  runs on a harder 12-city instance (no optimum claimed there):
  population 20 finds 369.63 while the default finds 341.31, mutation
  0.05 finds 359.50, tournament 5 finds 364.36 — one knob changed at
  a time, same seed, so the differences are attributable.

This is distinct from the Vehicle Route Optimizer on this profile,
which uses a genetic algorithm as one of four solvers for constrained
delivery routing: here evolution itself is the subject — operators,
selection pressure, mutation rates, and gaps to exact optima on two
classic problem families.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # pytest only; runtime is stdlib
.venv/bin/python -m pytest                  # run the test suite
python examples/demo.py                     # run the demo
```

Or use the CLI directly (after `pip install -e .`, or with `src` on
`PYTHONPATH`):

```bash
gaop demo        # TSP + knapsack demo, writes outputs/ reports + SVG curves
gaop benchmark   # seeded ground-truth benchmark (9 checks)
gaop sweep       # one-at-a-time parameter sweep on 12 fictional cities
gaop tsp         # GA on the 9-city demo instance only
gaop knapsack    # GA on the 18-item demo instance only
```

## Example output

```text
TSP instance demo-cities-9: 9 fictional cities
  GA    : best length 299.26 (optimum 299.26, optimal, evaluations 4700)
  random: best length 338.59 (same 4700 evaluations)
  best tour: [3, 7, 8, 4, 0, 5, 2, 1, 6]

Knapsack instance demo-pack-18: 18 fictional items, capacity 50
  GA    : best value 194 (optimum 194, optimal, evaluations 4700)
  random: best value 193 (same 4700 evaluations)
```

Parameter sweep (12 fictional cities, best length per setting):

```text
knob               value                   best length  evaluations
default            pop40/gen40/t3/m0.2          341.31         1560
population_size    20                           369.63          740
population_size    80                           341.31         3200
mutation_rate      0.05                         359.50         1560
mutation_rate      0.4                          341.31         1560
tournament_size    2                            346.17         1560
tournament_size    5                            364.36         1560
```

The demo also writes `outputs/demo_report.txt` plus SVG fitness
curves (`outputs/tsp_fitness.svg`, `outputs/knapsack_fitness.svg`).

## What's inside

| Module | What it does |
| --- | --- |
| `src/gaopt/problems.py` | Fictional TSP (9-city demo, 5-city hand-checkable line, 12-city sweep) and knapsack (18-item demo, 3-item hand-checkable) instances; brute-force and DP exact optima; random-search baselines |
| `src/gaopt/ga.py` | `GAConfig` with validation and exact evaluation counting, tournament selection, order/uniform crossover, swap/bit-flip mutation, knapsack repair, seeded GA runners for both problems |
| `src/gaopt/sweep.py` | One-at-a-time parameter sweep (population, mutation, tournament) |
| `src/gaopt/report.py` | Optimality-gap maths, ASCII fitness curves, SVG fitness curves, sweep table |
| `src/gaopt/benchmark.py` | Ground-truth benchmark: hand-computed optima, GA vs random at equal budget, no-impossible-answer checks, reproducibility |
| `src/gaopt/cli.py` | Command-line interface (`demo`, `benchmark`, `sweep`, `tsp`, `knapsack`) |

## Benchmark (seeded ground truth)

`gaop benchmark` checks, on fictional data only:

- The 5-city line instance's brute-force optimum is exactly 80, and
  the 3-item knapsack's DP optimum is B+C (value 15, weight 9).
- On both demo instances the GA beats random search given exactly
  the same number of evaluations.
- The GA never reports an impossible answer: TSP length is never
  below the brute-force optimum, knapsack value never above the DP
  optimum, and every reported solution is valid (permutation /
  capacity-feasible).
- Seeded runs are bit-for-bit reproducible.

Honest caveat: the demo instances are deliberately small enough to
solve exactly, which also makes them easy for a GA — it reaches the
optimum on both, and on the knapsack it beats random search by only
one point of value (194 vs 193). That says the implementation is
correct, not that a GA is needed (or best) for problems of this
size; the exact solvers in `problems.py` are faster here. The sweep's
12-city instance is where settings start to matter, and even there
the claim is only "these seeded runs differ", not a universal ranking
of parameters.

## Topics

genetic-algorithm, evolutionary-computation, travelling-salesman,
knapsack, optimization, tournament-selection, order-crossover,
metaheuristics, python, offline-ai

## License

MIT — see `LICENSE`.
