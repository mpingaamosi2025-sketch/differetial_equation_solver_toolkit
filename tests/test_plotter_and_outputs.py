"""Unit tests for Matplotlib labelled plotting and the 8-case test table generator."""

from pathlib import Path
import sympy as sp

from engine.dynamics_models import DynamicsModelSolver
from engine.laplace_solver import LaplaceSolver
from engine.plotter import (
    plot_dynamics_comparison,
    plot_laplace_response,
    plot_ode_solution,
)
from scripts.generate_outputs import build_test_table_rows, generate_all_outputs


def _assert_labelled_figure(fig):
    ax = fig.axes[0]
    assert ax.get_title().strip() != ""
    assert ax.get_xlabel().strip() != ""
    assert ax.get_ylabel().strip() != ""
    assert ax.get_legend() is not None
    assert len(ax.get_legend().get_texts()) >= 1


def test_dynamics_plot_has_labels_legend_and_valid_png(tmp_path):
    res = DynamicsModelSolver().solve(
        "newton_cooling",
        {"T0": 90, "T_env": 25, "t_ref": 10, "T_ref": 60, "t_end": 30},
        h1=2.0,
        h2=0.5,
    )
    out = tmp_path / "cooling.png"
    png_bytes, fig = plot_dynamics_comparison(res, save_path=out)

    assert png_bytes.startswith(b"\x89PNG")
    assert out.exists() and out.stat().st_size > 1000
    _assert_labelled_figure(fig)
    # 1 analytical + 2 Euler + 2 RK4 = 5 legend entries
    assert len(fig.axes[0].get_legend().get_texts()) == 5


def test_laplace_plot_has_labels_legend_and_valid_png(tmp_path):
    res = LaplaceSolver().solve(1, 3, 2, "2", y0=0, v0=0, t_max=6.0)
    out = tmp_path / "laplace.png"
    png_bytes, fig = plot_laplace_response(res, save_path=out)

    assert png_bytes.startswith(b"\x89PNG")
    assert out.exists() and out.stat().st_size > 1000
    _assert_labelled_figure(fig)


def test_ode_solution_plot_handles_particular_and_family():
    x = sp.Symbol("x", real=True)
    C = sp.Symbol("C", real=True)

    png_part, fig_part = plot_ode_solution(3 * sp.exp(-x), x)
    assert png_part.startswith(b"\x89PNG")
    _assert_labelled_figure(fig_part)

    png_fam, fig_fam = plot_ode_solution(C * sp.exp(-x), x)
    assert png_fam.startswith(b"\x89PNG")
    _assert_labelled_figure(fig_fam)


def test_documented_test_table_has_at_least_six_passing_cases(tmp_path):
    rows = build_test_table_rows()
    assert len(rows) >= 6
    assert all(row["passed"] for row in rows), [r for r in rows if not r["passed"]]

    summary = generate_all_outputs(output_root=tmp_path)
    assert summary["passed"] == summary["total"]
    assert Path(summary["test_table_path"]).exists()
    assert all(Path(g).exists() for g in summary["graphs"])
