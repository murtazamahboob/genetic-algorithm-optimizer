from gaopt.benchmark import benchmark_report, run_benchmark
from gaopt.cli import demo_report, main


def test_benchmark_all_checks_pass():
    checks = run_benchmark()
    assert len(checks) == 9
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_benchmark_report_counts():
    report = benchmark_report()
    assert "9/9 checks passed" in report
    assert "FAIL" not in report


def test_demo_report_mentions_both_problems_and_gaps():
    report = demo_report(write_outputs=False)
    assert "demo-cities-9" in report
    assert "demo-pack-18" in report
    assert "optimum" in report
    assert "random" in report


def test_cli_commands(capsys):
    assert main(["tsp"]) == 0
    assert "best length" in capsys.readouterr().out
    assert main(["knapsack"]) == 0
    assert "best value" in capsys.readouterr().out
    assert main(["sweep"]) == 0
    assert "mutation_rate" in capsys.readouterr().out
