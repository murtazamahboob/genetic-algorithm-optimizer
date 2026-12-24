"""Fictional problem instances with known optima, plus exact oracles.

Every city, item and number here is invented and generated in code from
fixed seeds. No real places, products or measurements are used. The
oracles (brute force for TSP, dynamic programming for knapsack) exist so
the genetic algorithm's results can be reported as honest optimality
gaps instead of unverifiable claims.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass


# ---------------------------------------------------------------- TSP ---

@dataclass(frozen=True)
class TSPInstance:
    name: str
    cities: tuple[tuple[float, float], ...]  # (x, y) per city, fictional units

    @property
    def n(self) -> int:
        return len(self.cities)

    def distance(self, a: int, b: int) -> float:
        (x1, y1), (x2, y2) = self.cities[a], self.cities[b]
        return math.hypot(x1 - x2, y1 - y2)

    def tour_length(self, tour: list[int] | tuple[int, ...]) -> float:
        """Closed-tour length: last city returns to the first."""
        if sorted(tour) != list(range(self.n)):
            raise ValueError(f"not a permutation of 0..{self.n - 1}: {tour!r}")
        total = 0.0
        for i in range(self.n):
            total += self.distance(tour[i], tour[(i + 1) % self.n])
        return total

    def brute_force_optimum(self) -> tuple[list[int], float]:
        """Exact optimum by enumerating tours with city 0 fixed first.

        Only sensible for small n (the bundled instance has 9 cities,
        i.e. 8! = 40320 tours)."""
        if self.n > 10:
            raise ValueError("brute force is only for n <= 10")
        best_tour: list[int] | None = None
        best_len = math.inf
        for rest in itertools.permutations(range(1, self.n)):
            tour = [0, *rest]
            length = self.tour_length(tour)
            if length < best_len:
                best_len, best_tour = length, tour
        assert best_tour is not None
        return best_tour, best_len

    def random_search(self, evaluations: int, seed: int) -> tuple[list[int], float]:
        """Best of `evaluations` uniformly random tours (same seed rules)."""
        rng = random.Random(seed)
        best_tour: list[int] | None = None
        best_len = math.inf
        for _ in range(evaluations):
            tour = list(range(self.n))
            rng.shuffle(tour)
            length = self.tour_length(tour)
            if length < best_len:
                best_len, best_tour = length, tour
        assert best_tour is not None
        return best_tour, best_len


def demo_tsp_instance() -> TSPInstance:
    """9 fictional cities from a fixed seed (brute-forceable)."""
    rng = random.Random(20261224)
    cities = tuple(
        (round(rng.uniform(0.0, 100.0), 2), round(rng.uniform(0.0, 100.0), 2))
        for _ in range(9)
    )
    return TSPInstance(name="demo-cities-9", cities=cities)


def line_tsp_instance() -> TSPInstance:
    """Hand-checkable instance: 5 cities on a line at x = 0,10,20,30,40.

    The optimal closed tour goes out along the line and straight back:
    40 out + 40 back = 80. Any tour that backtracks is longer."""
    return TSPInstance(
        name="line-5",
        cities=tuple((float(10 * i), 0.0) for i in range(5)),
    )


# ------------------------------------------------------------ Knapsack ---

@dataclass(frozen=True)
class KnapsackItem:
    name: str
    weight: int
    value: int


@dataclass(frozen=True)
class KnapsackInstance:
    name: str
    items: tuple[KnapsackItem, ...]
    capacity: int

    @property
    def n(self) -> int:
        return len(self.items)

    def totals(self, bits: list[int] | tuple[int, ...]) -> tuple[int, int]:
        """(total weight, total value) of a 0/1 selection."""
        if len(bits) != self.n or any(b not in (0, 1) for b in bits):
            raise ValueError(f"not a 0/1 selection of length {self.n}: {bits!r}")
        weight = sum(it.weight for it, b in zip(self.items, bits) if b)
        value = sum(it.value for it, b in zip(self.items, bits) if b)
        return weight, value

    def is_feasible(self, bits: list[int] | tuple[int, ...]) -> bool:
        return self.totals(bits)[0] <= self.capacity

    def dp_optimum(self) -> tuple[list[int], int, int]:
        """Exact optimum by dynamic programming over capacity.

        Returns (selection, total weight, total value)."""
        # Full DP table (small n, clarity over cleverness):
        # table[i][c] = best value using the first i items within capacity c.
        table = [[0] * (self.capacity + 1) for _ in range(self.n + 1)]
        for i in range(1, self.n + 1):
            item = self.items[i - 1]
            for c in range(self.capacity + 1):
                if item.weight <= c:
                    table[i][c] = max(
                        table[i - 1][c],
                        table[i - 1][c - item.weight] + item.value,
                    )
                else:
                    table[i][c] = table[i - 1][c]
        bits = [0] * self.n
        c = self.capacity
        for i in range(self.n, 0, -1):
            if table[i][c] != table[i - 1][c]:
                bits[i - 1] = 1
                c -= self.items[i - 1].weight
        weight, value = self.totals(bits)
        assert value == table[self.n][self.capacity]
        return bits, weight, value

    def random_search(self, evaluations: int, seed: int) -> tuple[list[int], int, int]:
        """Best feasible value among `evaluations` random selections.

        A random selection is repaired (see ga.repair_knapsack) so the
        comparison with the GA is apples-to-apples: both only ever
        report feasible solutions."""
        from .ga import repair_knapsack

        rng = random.Random(seed)
        best_bits: list[int] | None = None
        best_value = -1
        best_weight = 0
        for _ in range(evaluations):
            bits = repair_knapsack(
                self, [rng.randint(0, 1) for _ in range(self.n)]
            )
            weight, value = self.totals(bits)
            if value > best_value:
                best_bits, best_value, best_weight = bits, value, weight
        assert best_bits is not None
        return best_bits, best_weight, best_value


def demo_knapsack_instance() -> KnapsackInstance:
    """18 fictional items from a fixed seed, capacity 50."""
    rng = random.Random(20261225)
    items = tuple(
        KnapsackItem(
            name=f"item-{i:02d}",
            weight=rng.randint(2, 12),
            value=rng.randint(3, 25),
        )
        for i in range(18)
    )
    return KnapsackInstance(name="demo-pack-18", items=items, capacity=50)


def tiny_knapsack_instance() -> KnapsackInstance:
    """Hand-checkable: capacity 10; best is items B+C (w 4+5=9, v 7+8=15).

    A (w7) cannot pair with B or C within capacity, so B+C is the
    unique optimum."""
    return KnapsackInstance(
        name="tiny-3",
        items=(
            KnapsackItem("A", weight=7, value=9),
            KnapsackItem("B", weight=4, value=7),
            KnapsackItem("C", weight=5, value=8),
        ),
        capacity=10,
    )


def sweep_tsp_instance() -> TSPInstance:
    """12 fictional cities for the parameter sweep.

    Larger than the 9-city demo so the GA does not trivially reach
    the optimum under every setting; no brute-force optimum is
    claimed for this instance (12 cities is too many to enumerate),
    the sweep only compares best lengths across settings."""
    rng = random.Random(777)
    cities = tuple(
        (round(rng.uniform(0.0, 100.0), 2), round(rng.uniform(0.0, 100.0), 2))
        for _ in range(12)
    )
    return TSPInstance(name="sweep-cities-12", cities=cities)
