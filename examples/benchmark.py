"""Run the benchmark without installing: python examples/benchmark.py"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gaopt.benchmark import benchmark_report

if __name__ == "__main__":
    print(benchmark_report())
