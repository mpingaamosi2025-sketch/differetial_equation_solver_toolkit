"""Unit tests for Part C: custom Euler & RK4 methods and all four dynamics models."""

import numpy as np
import pytest

from engine.dynamics_models import DynamicsModelSolver
from engine.numerical_methods import compute_max_error, euler_method, rk4_method


def test_euler_and_rk4_convergence_orders():
    # Test problem: dy/dt = -y, y(0) = 1 => y(t) = exp(-t)
    rhs = lambda _t, y: -y
    exact = lambda t: np.exp(-t)

    t_e1, y_e1 = euler_method(rhs, 0.0, 1.0, 2.0, 0.2)
    t_e2, y_e2 = euler_method(rhs, 0.0, 1.0, 2.0, 0.1)
    err_e1, _ = compute_max_error(t_e1, y_e1, exact)
    err_e2, _ = compute_max_error(t_e2, y_e2, exact)

    t_r1, y_r1 = rk4_method(rhs, 0.0, 1.0, 2.0, 0.2)
    t_r2, y_r2 = rk4_method(rhs, 0.0, 1.0, 2.0, 0.1)
    err_r1, _ = compute_max_error(t_r1, y_r1, exact)
    err_r2, _ = compute_max_error(t_r2, y_r2, exact)

    # Euler is O(h): halving h roughly halves error.
    assert 1.8 < (err_e1 / err_e2) < 2.3
    # RK4 is O(h^4): halving h reduces error by roughly 16x.
    assert 14.0 < (err_r1 / err_r2) < 18.0
    # RK4 is orders of magnitude more accurate than Euler at the same step size.
    assert err_r2 < err_e2 * 1e-4


def test_newton_cooling_assignment_data():
    solver = DynamicsModelSolver()
    res = solver.solve(
        "newton_cooling",
        {"T0": 90, "T_env": 25, "t_ref": 10, "T_ref": 60, "t_end": 30},
        h1=2.0,
        h2=0.5,
    )

    assert res.success is True
    expected_T30 = 25.0 + 65.0 * (35.0 / 65.0) ** 3  # ~35.148976 deg C
    assert abs(res.target_value - expected_T30) < 1e-6
    assert len(res.runs) == 4
    assert res.scipy_max_diff < 1e-7

    rk4_fine = next(r for r in res.runs if r.method_name == "RK4" and r.step_size == 0.5)
    euler_fine = next(r for r in res.runs if r.method_name == "Euler" and r.step_size == 0.5)
    assert rk4_fine.max_error < euler_fine.max_error
    assert rk4_fine.max_error < 1e-6


@pytest.mark.parametrize(
    ("model_key", "params", "h1", "h2", "expected_val"),
    [
        ("rate_of_mixtures", {"V": 100, "S0": 5, "r": 4, "t_end": 50}, 5.0, 1.0, 5.0 * np.exp(-2.0)),
        ("population_dynamics", {"P0": 1000, "t_double": 5, "t_end": 24}, 2.0, 0.5, 1000.0 * (2.0 ** (24.0 / 5.0))),
        (
            "mechanical_vibration",
            {"m": 1, "c": 2, "k": 5, "y0": 1, "v0": 0, "t_end": 6},
            0.2,
            0.05,
            np.exp(-6.0) * (np.cos(12.0) + 0.5 * np.sin(12.0)),
        ),
    ],
)
def test_other_three_assignment_models(model_key, params, h1, h2, expected_val):
    res = DynamicsModelSolver().solve(model_key, params, h1=h1, h2=h2)
    assert res.success is True
    assert abs(res.target_value - expected_val) < 1e-6
    assert res.scipy_max_diff / max(1.0, abs(expected_val)) < 1e-8
    rk4_runs = [r for r in res.runs if r.method_name == "RK4"]
    euler_runs = [r for r in res.runs if r.method_name == "Euler"]
    assert min(r.max_error for r in rk4_runs) < min(r.max_error for r in euler_runs)


def test_dynamics_validation_rejects_bad_step_sizes():
    solver = DynamicsModelSolver()
    params = {"T0": 90, "T_env": 25, "t_ref": 10, "T_ref": 60, "t_end": 30}

    assert solver.solve("newton_cooling", params, h1=-1.0, h2=0.5).success is False
    assert solver.solve("newton_cooling", params, h1=1.0, h2=1.0).success is False
    assert solver.solve("newton_cooling", params, h1="abc", h2=0.5).success is False
