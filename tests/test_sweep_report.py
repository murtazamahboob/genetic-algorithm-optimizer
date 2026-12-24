from gaopt.ga import GAConfig, run_ga_tsp
from gaopt.problems import demo_tsp_instance
from gaopt.report import fitness_curve_svg, fitness_curve_text, optimality_gap, sweep_table
from gaopt.sweep import sweep_tsp


def test_optimality_gap_math():
    assert optimality_gap(100.0, 100.0, maximize=False) == 0.0
    assert optimality_gap(110.0, 100.0, maximize=False) == 10.0
    assert optimality_gap(90.0, 100.0, maximize=True) == 10.0
    assert optimality_gap(5.0, 0.0, maximize=False) == 0.0


def test_fitness_curve_text_has_one_line_per_generation():
    text = fitness_curve_text([10.0, 8.0, 8.0, 5.0])
    assert len(text.splitlines()) == 4
    assert "gen   0" in text


def test_fitness_curve_svg_is_well_formed_enough():
    svg = fitness_curve_svg([10.0, 8.0, 5.0], "test curve")
    assert svg.startswith("<svg")
    assert "<polyline" in svg
    assert "test curve" in svg


def test_sweep_covers_each_knob_and_stays_valid():
    inst = demo_tsp_instance()
    _, optimum = inst.brute_force_optimum()
    rows = sweep_tsp(inst, GAConfig(population_size=20, generations=15))
    knobs = {row.knob for row in rows}
    assert knobs == {"default", "population_size", "mutation_rate", "tournament_size"}
    assert len(rows) == 7
    for row in rows:
        assert row.best_length >= optimum - 1e-9
        assert row.evaluations > 0
    assert "population_size" in sweep_table(rows)


def test_sweep_is_reproducible():
    inst = demo_tsp_instance()
    cfg = GAConfig(population_size=20, generations=10)
    assert sweep_tsp(inst, cfg) == sweep_tsp(inst, cfg)
