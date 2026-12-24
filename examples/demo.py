"""Run the demo without installing the package: python examples/demo.py"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gaopt.cli import demo_report

if __name__ == "__main__":
    print(demo_report())
