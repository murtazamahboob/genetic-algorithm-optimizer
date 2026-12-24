"""Genetic algorithm from scratch: selection, crossover, mutation, elitism.

One seeded `random.Random` drives every stochastic choice, so a given
(instance, config, seed) triple always produces exactly the same run —
that reproducibility is what the tests pin down. No wall clock, no
global RNG, no third-party code.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .problems import KnapsackInstance, TSPInstance


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 60
    generations: int = 80
    tournament_size: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    elitism: int = 2
    seed: int = 42

    def validate(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [2, population_size]")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if not 0 <= self.elitism < self.population_size:
            raise ValueError("elitism must be in [0, population_size)")

    @property
    def evaluations(self) -> int:
        """Fitness evaluations: initial population + one per child.

        Elites are carried over without re-evaluation, so the count is
        pop + generations * (pop - elitism)."""
        return self.population_size + self.generations * (
            self.population_size - self.elitism
        )


@dataclass
class GAResult:
    best: list[int]
    best_fitness: float
    history: list[float] = field(default_factory=list)  # best per generation
    evaluations: int = 0


# ------------------------------------------------------------ operators ---

def tournament_select(
    fitness: list[float], tournament_size: int, rng: random.Random, maximize: bool
) -> int:
    """Index of the winner of one tournament (best of k random rivals)."""
    contenders = [rng.randrange(len(fitness)) for _ in range(tournament_size)]
    if maximize:
        return max(contenders, key=lambda i: fitness[i])
    return min(contenders, key=lambda i: fitness[i])


def order_crossover(
    parent1: list[int], parent2: list[int], rng: random.Random
) -> list[int]:
    """Order crossover (OX) for permutations.

    Copy a random slice of parent1, then fill the remaining positions
    in parent2's order. The child is always a valid permutation."""
    n = len(parent1)
    if sorted(parent1) != sorted(parent2) or len(set(parent1)) != n:
        raise ValueError("order crossover needs two permutations of one set")
    a, b = sorted(rng.sample(range(n), 2))
    child: list[int | None] = [None] * n
    child[a : b + 1] = parent1[a : b + 1]
    taken = set(parent1[a : b + 1])
    fill = [g for g in parent2 if g not in taken]
    it = iter(fill)
    return [g if g is not None else next(it) for g in child]


def swap_mutation(tour: list[int], rng: random.Random) -> list[int]:
    """Swap two random positions (always keeps a permutation valid)."""
    child = list(tour)
    i, j = rng.sample(range(len(child)), 2)
    child[i], child[j] = child[j], child[i]
    return child


def uniform_crossover(
    parent1: list[int], parent2: list[int], rng: random.Random
) -> list[int]:
    """Per-gene coin flip between the two parents (for bitstrings)."""
    if len(parent1) != len(parent2):
        raise ValueError("parents must have the same length")
    return [a if rng.random() < 0.5 else b for a, b in zip(parent1, parent2)]


def bitflip_mutation(bits: list[int], per_gene_rate: float, rng: random.Random) -> list[int]:
    return [1 - b if rng.random() < per_gene_rate else b for b in bits]


def repair_knapsack(instance: KnapsackInstance, bits: list[int]) -> list[int]:
    """Make a selection feasible by dropping lowest value/weight items.

    Deterministic: ties break toward the higher index, so the same
    input always repairs to the same output."""
    out = list(bits)
    weight, _ = instance.totals(out)
    while weight > instance.capacity:
        chosen = [i for i, b in enumerate(out) if b]
        worst = min(
            chosen,
            key=lambda i: (
                instance.items[i].value / instance.items[i].weight,
                -i,
            ),
        )
        out[worst] = 0
        weight -= instance.items[worst].weight
    return out


# ------------------------------------------------------------- TSP GA ---

def run_ga_tsp(instance: TSPInstance, config: GAConfig) -> GAResult:
    """Evolve permutations; fitness is tour length (minimise)."""
    config.validate()
    rng = random.Random(config.seed)
    n = instance.n

    def random_tour() -> list[int]:
        tour = list(range(n))
        rng.shuffle(tour)
        return tour

    population = [random_tour() for _ in range(config.population_size)]
    fitness = [instance.tour_length(t) for t in population]
    evaluations = len(population)
    best_idx = min(range(len(population)), key=lambda i: fitness[i])
    result = GAResult(
        best=list(population[best_idx]),
        best_fitness=fitness[best_idx],
        history=[fitness[best_idx]],
        evaluations=evaluations,
    )

    for _ in range(config.generations):
        order = sorted(range(len(population)), key=lambda i: fitness[i])
        new_population = [list(population[i]) for i in order[: config.elitism]]
        new_fitness = [fitness[i] for i in order[: config.elitism]]
        while len(new_population) < config.population_size:
            p1 = population[tournament_select(fitness, config.tournament_size, rng, maximize=False)]
            p2 = population[tournament_select(fitness, config.tournament_size, rng, maximize=False)]
            child = (
                order_crossover(p1, p2, rng)
                if rng.random() < config.crossover_rate
                else list(p1)
            )
            if rng.random() < config.mutation_rate:
                child = swap_mutation(child, rng)
            new_population.append(child)
            new_fitness.append(instance.tour_length(child))
            evaluations += 1
        population, fitness = new_population, new_fitness
        gen_best = min(range(len(population)), key=lambda i: fitness[i])
        result.history.append(fitness[gen_best])
        if fitness[gen_best] < result.best_fitness:
            result.best = list(population[gen_best])
            result.best_fitness = fitness[gen_best]
    result.evaluations = evaluations
    return result


# --------------------------------------------------------- Knapsack GA ---

def run_ga_knapsack(instance: KnapsackInstance, config: GAConfig) -> GAResult:
    """Evolve bitstrings; fitness is total value (maximise), repaired
    so every individual ever evaluated is capacity-feasible."""
    config.validate()
    rng = random.Random(config.seed)
    n = instance.n
    per_gene = config.mutation_rate / max(n, 1) * 4  # ~0.8 flips/child at 0.2

    def random_bits() -> list[int]:
        return repair_knapsack(instance, [rng.randint(0, 1) for _ in range(n)])

    def value_of(bits: list[int]) -> float:
        return float(instance.totals(bits)[1])

    population = [random_bits() for _ in range(config.population_size)]
    fitness = [value_of(b) for b in population]
    evaluations = len(population)
    best_idx = max(range(len(population)), key=lambda i: fitness[i])
    result = GAResult(
        best=list(population[best_idx]),
        best_fitness=fitness[best_idx],
        history=[fitness[best_idx]],
        evaluations=evaluations,
    )

    for _ in range(config.generations):
        order = sorted(range(len(population)), key=lambda i: fitness[i], reverse=True)
        new_population = [list(population[i]) for i in order[: config.elitism]]
        new_fitness = [fitness[i] for i in order[: config.elitism]]
        while len(new_population) < config.population_size:
            p1 = population[tournament_select(fitness, config.tournament_size, rng, maximize=True)]
            p2 = population[tournament_select(fitness, config.tournament_size, rng, maximize=True)]
            child = (
                uniform_crossover(p1, p2, rng)
                if rng.random() < config.crossover_rate
                else list(p1)
            )
            child = bitflip_mutation(child, per_gene, rng)
            child = repair_knapsack(instance, child)
            new_population.append(child)
            new_fitness.append(value_of(child))
            evaluations += 1
        population, fitness = new_population, new_fitness
        gen_best = max(range(len(population)), key=lambda i: fitness[i])
        result.history.append(fitness[gen_best])
        if fitness[gen_best] > result.best_fitness:
            result.best = list(population[gen_best])
            result.best_fitness = fitness[gen_best]
    result.evaluations = evaluations
    return result
