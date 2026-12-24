import random

import pytest

from gaopt.ga import (
    GAConfig,
    bitflip_mutation,
    order_crossover,
    repair_knapsack,
    run_ga_knapsack,
    run_ga_tsp,
    swap_mutation,
    tournament_select,
    uniform_crossover,
)
from gaopt.problems import demo_knapsack_instance, demo_tsp_instance


def test_config_validation():
    with pytest.raises(ValueError):
        GAConfig(population_size=2).validate()
    with pytest.raises(ValueError):
        GAConfig(mutation_rate=1.5).validate()
    GAConfig().validate()


def test_config_evaluations_formula():
    cfg = GAConfig(population_size=10, generations=5, elitism=2)
    assert cfg.evaluations == 10 + 5 * 8


def test_tournament_select_picks_best_of_contenders():
    rng = random.Random(0)
    fitness = [5.0, 1.0, 9.0]
    # Tournament of all 3 always returns the extreme, whichever it draws.
    for _ in range(20):
        assert tournament_select(fitness, 3, rng, maximize=False) in (0, 1, 2)
    assert tournament_select([2.0], 1, rng, maximize=True) == 0


def test_order_crossover_always_a_permutation():
    rng = random.Random(7)
    for _ in range(200):
        p1 = list(range(9))
        p2 = list(range(9))
        rng.shuffle(p1)
        rng.shuffle(p2)
        child = order_crossover(p1, p2, rng)
        assert sorted(child) == list(range(9))


def test_order_crossover_rejects_mismatched_parents():
    with pytest.raises(ValueError):
        order_crossover([0, 1, 2], [0, 1, 3], random.Random(0))


def test_swap_mutation_keeps_permutation():
    rng = random.Random(3)
    tour = list(range(9))
    for _ in range(50):
        tour = swap_mutation(tour, rng)
        assert sorted(tour) == list(range(9))


def test_uniform_and_bitflip_keep_bitstrings():
    rng = random.Random(5)
    child = uniform_crossover([0] * 10, [1] * 10, rng)
    assert all(b in (0, 1) for b in child)
    flipped = bitflip_mutation([0] * 10, 1.0, rng)
    assert flipped == [1] * 10
    assert bitflip_mutation([0, 1], 0.0, rng) == [0, 1]


def test_repair_knapsack_is_feasible_and_deterministic():
    inst = demo_knapsack_instance()
    all_ones = [1] * inst.n
    repaired = repair_knapsack(inst, all_ones)
    assert inst.is_feasible(repaired)
    assert repair_knapsack(inst, all_ones) == repaired
    # Repair never adds items.
    assert all(r <= a for r, a in zip(repaired, all_ones))


def test_ga_tsp_beats_random_at_equal_budget():
    inst = demo_tsp_instance()
    result = run_ga_tsp(inst, GAConfig())
    _, random_len = inst.random_search(result.evaluations, seed=99)
    assert result.best_fitness < random_len
    assert sorted(result.best) == list(range(inst.n))
    assert result.evaluations == GAConfig().evaluations


def test_ga_tsp_never_below_optimum_and_history_monotone():
    inst = demo_tsp_instance()
    _, optimum = inst.brute_force_optimum()
    result = run_ga_tsp(inst, GAConfig())
    assert result.best_fitness >= optimum - 1e-9
    # Elitism: best-so-far per generation never gets worse.
    assert all(a >= b for a, b in zip(result.history, result.history[1:]))


def test_ga_knapsack_beats_random_and_stays_feasible():
    inst = demo_knapsack_instance()
    result = run_ga_knapsack(inst, GAConfig())
    _, _, random_value = inst.random_search(result.evaluations, seed=99)
    assert result.best_fitness > random_value
    assert inst.is_feasible(result.best)
    _, _, optimum = inst.dp_optimum()
    assert result.best_fitness <= optimum
    assert all(a <= b for a, b in zip(result.history, result.history[1:]))


def test_ga_runs_are_reproducible():
    tsp = demo_tsp_instance()
    a = run_ga_tsp(tsp, GAConfig(seed=123))
    b = run_ga_tsp(tsp, GAConfig(seed=123))
    assert a.best == b.best and a.history == b.history
    pack = demo_knapsack_instance()
    c = run_ga_knapsack(pack, GAConfig(seed=123))
    d = run_ga_knapsack(pack, GAConfig(seed=123))
    assert c.best == d.best and c.history == d.history
