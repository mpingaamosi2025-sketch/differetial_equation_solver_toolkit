"""
Headless Matplotlib plotting engine for the ODE Solver Toolkit.

Uses Figure + FigureCanvasAgg so figures can be safely rendered into PNG bytes
for Kivy Image widgets and exported at 300 DPI for the assignment report.
Every graph includes a title, labelled axes with units, grid, and legend.
"""

from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import sympy as sp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from models.solver_results import DynamicsComparisonResult, LaplaceResult


def _figure_to_png(fig: Figure, dpi: int = 160, save_path: Optional[Union[str, Path]] = None) -> bytes:
    """Rasterize a Matplotlib Figure into PNG bytes and optionally save to disk at 300 DPI."""
    FigureCanvasAgg(fig)
    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", dpi=300, bbox_inches="tight")

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


def plot_dynamics_comparison(
    result: DynamicsComparisonResult,
    *,
    dpi: int = 160,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[bytes, Figure]:
    """
    Plot analytical, Euler (two step sizes), and RK4 (two step sizes) solutions
    on a single labelled graph for Part C.
    """
    if not result.success or result.t_dense is None or result.y_exact_dense is None:
        raise ValueError("Cannot plot an unsuccessful dynamics comparison result.")

    fig = Figure(figsize=(8.2, 4.8), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111)

    # Analytical baseline curve
    ax.plot(
        result.t_dense,
        result.y_exact_dense,
        color="#111827",
        linewidth=2.4,
        label="Analytical (Exact)",
        zorder=5,
    )

    # Distinct visual styles so Euler and RK4 runs for both step sizes remain legible.
    euler_styles = [
        {"color": "#dc2626", "linestyle": "--", "marker": "o", "markersize": 4.2, "linewidth": 1.6},
        {"color": "#f97316", "linestyle": "-.", "marker": "s", "markersize": 3.0, "linewidth": 1.4},
    ]
    rk4_styles = [
        {"color": "#2563eb", "linestyle": ":", "marker": "^", "markersize": 4.5, "linewidth": 1.8},
        {"color": "#16a34a", "linestyle": "--", "marker": "d", "markersize": 3.0, "linewidth": 1.5},
    ]

    euler_idx = 0
    rk4_idx = 0
    for run in result.runs:
        n_pts = len(run.t_values)
        markevery = max(1, n_pts // 18)
        if run.method_name == "Euler":
            style = euler_styles[euler_idx % len(euler_styles)]
            euler_idx += 1
        else:
            style = rk4_styles[rk4_idx % len(rk4_styles)]
            rk4_idx += 1

        ax.plot(
            run.t_values,
            run.y_values,
            label=f"{run.method_name} (h = {run.step_size:g}, max err = {run.max_error:.2e})",
            markevery=markevery,
            alpha=0.92,
            **style,
        )

    ax.set_title(result.plot_title or f"{result.model_name}: Analytical vs. Euler and RK4", fontsize=12, fontweight="bold")
    ax.set_xlabel(result.x_label, fontsize=10.5)
    ax.set_ylabel(result.y_label, fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.95)

    return _figure_to_png(fig, dpi=dpi, save_path=save_path), fig


def plot_laplace_response(
    result: LaplaceResult,
    *,
    dpi: int = 160,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[bytes, Figure]:
    """
    Plot the Laplace transform solution y(t) over 0 <= t <= t_max (default [0, 6])
    together with its steady-state asymptote when finite (Part D).
    """
    if not result.success or result.t_values is None or result.y_values is None:
        raise ValueError("Cannot plot an unsuccessful Laplace result.")

    fig = Figure(figsize=(8.0, 4.6), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111)

    ax.plot(
        result.t_values,
        result.y_values,
        color="#1d4ed8",
        linewidth=2.3,
        label=f"Laplace Solution: {result.y_t_str}",
    )

    if result.steady_state_value is not None and np.isfinite(result.steady_state_value):
        ax.axhline(
            result.steady_state_value,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label=f"Steady-state limit (y = {result.steady_state_value:g})",
        )

    t0, t1 = result.t_range
    ax.set_xlim(t0, t1)
    ax.set_title(
        f"Laplace Transform Solution for {result.equation_display} ({t0:g} <= t <= {t1:g})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Time t (seconds)", fontsize=10.5)
    ax.set_ylabel("Response y(t) (units)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9, framealpha=0.95)

    return _figure_to_png(fig, dpi=dpi, save_path=save_path), fig


def plot_ode_solution(
    solution_expr: sp.Expr,
    var: sp.Symbol,
    *,
    x_range: Tuple[float, float] = (-2.0, 4.0),
    title: str = "ODE Solution Curve",
    xlabel: str = "Independent Variable x (units)",
    ylabel: str = "Solution y(x) (units)",
    legend_label: Optional[str] = None,
    dpi: int = 160,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[bytes, Figure]:
    """
    Plot an explicit symbolic ODE solution (Part A or Part B).
    If arbitrary constants (C, C1, C2) remain free, plots a representative family of curves.
    """
    fig = Figure(figsize=(7.6, 4.4), dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111)

    x_vals = np.linspace(x_range[0], x_range[1], 400)
    free_consts = sorted([sym for sym in solution_expr.free_symbols if sym != var], key=lambda s: s.name)

    curves = []
    if not free_consts:
        curves.append((solution_expr, legend_label or f"y({var}) = {solution_expr}"))
    elif len(free_consts) == 1:
        const = free_consts[0]
        for val in (-2, -1, 0, 1, 2):
            curves.append((solution_expr.subs(const, val), f"{const.name} = {val}"))
    else:
        c1, c2 = free_consts[0], free_consts[1]
        for v1, v2 in [(1, 0), (0, 1), (1, 1), (-1, 1)]:
            subs_map = {c1: v1, c2: v2}
            for extra in free_consts[2:]:
                subs_map[extra] = 0
            curves.append((solution_expr.subs(subs_map), f"{c1.name}={v1}, {c2.name}={v2}"))

    plotted_any = False
    for expr_curve, label in curves:
        try:
            num_fn = sp.lambdify(var, expr_curve, modules="numpy")
            raw = num_fn(x_vals)
            if np.ndim(raw) == 0:
                y_vals = np.full_like(x_vals, float(np.real(raw)), dtype=float)
            else:
                y_vals = np.asarray(raw, dtype=complex)
                # Mask points with non-negligible imaginary part or extreme blow-up.
                y_real = np.where(np.abs(np.imag(y_vals)) < 1e-6, np.real(y_vals), np.nan)
                y_vals = np.where(np.abs(y_real) < 1e4, y_real, np.nan)
            if np.any(np.isfinite(y_vals)):
                ax.plot(x_vals, y_vals, linewidth=2.0, label=label)
                plotted_any = True
        except Exception:
            continue

    if not plotted_any:
        raise ValueError(f"Could not evaluate real plot values for expression {solution_expr} on {x_range}.")

    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.95)

    return _figure_to_png(fig, dpi=dpi, save_path=save_path), fig
