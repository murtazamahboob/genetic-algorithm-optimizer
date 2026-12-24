"""Text and SVG reports: fitness curves you can check by eye."""

from __future__ import annotations

from .ga import GAResult
from .sweep import SweepRow


def optimality_gap(found: float, optimum: float, maximize: bool) -> float:
    """Relative gap to the known optimum, as a percentage.

    0.0 means the optimum was reached. The report never calls a
    solution 'optimal' unless this is exactly 0."""
    if optimum == 0:
        return 0.0
    if maximize:
        return 100.0 * (optimum - found) / optimum
    return 100.0 * (found - optimum) / optimum


def fitness_curve_text(history: list[float], width: int = 40) -> str:
    """One ASCII bar per generation (best fitness so far per gen)."""
    if not history:
        return "(no generations)"
    lo, hi = min(history), max(history)
    span = hi - lo or 1.0
    lines = []
    for gen, value in enumerate(history):
        filled = int(round(width * (value - lo) / span))
        lines.append(f"gen {gen:3d} {value:10.2f} |{'#' * filled}")
    return "\n".join(lines)


def fitness_curve_svg(history: list[float], title: str, width: int = 640, height: int = 240) -> str:
    """A minimal, deterministic SVG polyline of the fitness history."""
    if len(history) < 2:
        history = history + history
    lo, hi = min(history), max(history)
    span = hi - lo or 1.0
    pad = 30
    points = []
    for i, value in enumerate(history):
        x = pad + (width - 2 * pad) * i / (len(history) - 1)
        y = height - pad - (height - 2 * pad) * (value - lo) / span
        points.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(points)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f"<title>{title}</title>\n"
        f'<rect width="{width}" height="{height}" fill="white"/>\n'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{polyline}"/>\n'
        f'<text x="{pad}" y="20" font-family="monospace" font-size="13">{title}</text>\n'
        f'<text x="{pad}" y="{height - 8}" font-family="monospace" font-size="11">'
        f"min {lo:.2f}  max {hi:.2f}  generations {len(history) - 1}</text>\n"
        "</svg>\n"
    )


def sweep_table(rows: list[SweepRow]) -> str:
    lines = [
        f"{'knob':<18} {'value':<22} {'best length':>12} {'evaluations':>12}",
        "-" * 68,
    ]
    for row in lines:
        pass
    for row in rows:
        lines.append(
            f"{row.knob:<18} {str(row.value):<22} {row.best_length:>12.2f} {row.evaluations:>12}"
        )
    return "\n".join(lines)


def tsp_result_line(label: str, result: GAResult, optimum: float) -> str:
    gap = optimality_gap(result.best_fitness, optimum, maximize=False)
    verdict = "optimal" if gap == 0.0 else f"gap {gap:.2f}%"
    return (
        f"{label}: best length {result.best_fitness:.2f} "
        f"(optimum {optimum:.2f}, {verdict}, evaluations {result.evaluations})"
    )


def knapsack_result_line(label: str, result: GAResult, optimum: float) -> str:
    gap = optimality_gap(result.best_fitness, optimum, maximize=True)
    verdict = "optimal" if gap == 0.0 else f"gap {gap:.2f}%"
    return (
        f"{label}: best value {result.best_fitness:.0f} "
        f"(optimum {optimum:.0f}, {verdict}, evaluations {result.evaluations})"
    )
