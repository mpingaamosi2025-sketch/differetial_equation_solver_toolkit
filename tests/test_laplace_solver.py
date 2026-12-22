"""Unit tests for Part D: Laplace transform IVP solver."""

import numpy as np
import sympy as sp

from engine.laplace_solver import LaplaceSolver


def test_part_d_required_assignment_ivp():
    solver = LaplaceSolver()
    res = solver.solve(a=1, b=3, c=2, forcing="2", y0=0, v0=0, t_max=6.0)

    assert res.success is True
    assert res.verified is True

    s = solver.s
    t = solver.t
    expected_Ys = 2 / (s * (s + 1) * (s + 2))
    expected_pf = 1 / s - 2 / (s + 1) + 1 / (s + 2)
    expected_yt = 1 - 2 * sp.exp(-t) + sp.exp(-2 * t)

    assert sp.simplify(res.Y_s_expr - expected_Ys) == 0
    assert sp.simplify(res.partial_fractions_expr - expected_pf) == 0
    assert sp.simplify(res.y_t_expr - expected_yt) == 0
    assert res.long_term_limit == "1"
    assert res.steady_state_value == 1.0
    assert res.t_range == (0.0, 6.0)
    assert len(res.t_values) == 400
    assert np.isclose(res.y_values[0], 0.0, atol=1e-9)
    assert np.isclose(res.y_values[-1], 1 - 2 * np.exp(-6.0) + np.exp(-12.0), atol=1e-6)


def test_laplace_unseen_nonzero_initial_conditions():
    # y'' + 4*y = 0, y(0) = 1, y'(0) = 2 => y(t) = cos(2t) + sin(2t)
    solver = LaplaceSolver()
    res = solver.solve(a=1, b=0, c=4, forcing="0", y0=1, v0=2, t_max=6.0)

    assert res.success is True
    assert res.verified is True
    t = solver.t
    expected = sp.cos(2 * t) + sp.sin(2 * t)
    assert sp.simplify(sp.expand_trig(res.y_t_expr - expected)) == 0
    assert "Oscillates" in res.long_term_limit


def test_laplace_first_order_ivp():
    # y' + 2*y = 4, y(0) = 0 => y(t) = 2 - 2*exp(-2*t)
    solver = LaplaceSolver()
    res = solver.solve(a=0, b=1, c=2, forcing="4", y0=0, v0="", t_max=5.0)

    assert res.success is True
    assert res.verified is True
    t = solver.t
    assert sp.simplify(res.y_t_expr - (2 - 2 * sp.exp(-2 * t))) == 0
    assert res.long_term_limit == "2"


def test_laplace_invalid_inputs():
    solver = LaplaceSolver()
    assert solver.solve(a=0, b=0, c=2, forcing="2", y0=0, v0=0).success is False
    assert solver.solve(a="bad", b=3, c=2, forcing="2", y0=0, v0=0).success is False
    assert solver.solve(a=1, b=3, c=2, forcing="2", y0=0, v0=0, t_max=-1).success is False
