import pytest

from gaopt.problems import (
    demo_knapsack_instance,
    demo_tsp_instance,
    line_tsp_instance,
    tiny_knapsack_instance,
)


def test_line_tsp_optimum_is_80():
    tour, length = line_tsp_instance().brute_force_optimum()
    assert length == 80.0
    assert sorted(tour) == list(range(5))


def test_tour_length_rejects_non_permutation():
    with pytest.raises(ValueError):
        demo_tsp_instance().tour_length([0, 0, 1])


def test_tiny_knapsack_dp_optimum():
    bits, weight, value = tiny_knapsack_instance().dp_optimum()
    assert bits == [0, 1, 1]
    assert (weight, value) == (9, 15)


def test_demo_instances_are_deterministic():
    assert demo_tsp_instance() == demo_tsp_instance()
    assert demo_knapsack_instance() == demo_knapsack_instance()
    assert demo_tsp_instance().n == 9
    assert demo_knapsack_instance().n == 18


def test_demo_tsp_brute_force_is_a_valid_tour():
    inst = demo_tsp_instance()
    tour, length = inst.brute_force_optimum()
    assert inst.tour_length(tour) == pytest.approx(length)
    # No random tour in a small sample beats the exact optimum.
    _, random_len = inst.random_search(200, seed=1)
    assert random_len >= length


def test_demo_knapsack_dp_optimum_is_feasible_and_best():
    inst = demo_knapsack_instance()
    bits, weight, value = inst.dp_optimum()
    assert inst.is_feasible(bits)
    assert inst.totals(bits) == (weight, value)
    _, _, random_value = inst.random_search(200, seed=1)
    assert random_value <= value


def test_knapsack_totals_rejects_bad_bits():
    with pytest.raises(ValueError):
        demo_knapsack_instance().totals([0, 2])
