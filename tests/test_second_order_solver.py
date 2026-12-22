"""Unit tests for Part B: Second-order constant-coefficient ODE solver."""

import pytest
import sympy as sp

from engine.second_order_solver import SecondOrderSolver


def test_distinct_real_roots_homogeneous_and_ivp():
    solver = SecondOrderSolver()
    x = solver.x
    res = solver.solve(1, -3, 2, "0", x0=0, y0=1, v0=0)

    assert res.success is True
    assert res.verified is True
    assert res.dsolve_agreement is True
    assert "Distinct Real" in res.root_case
    assert set(res.roots) == {sp.Integer(1), sp.Integer(2)}
    assert sp.simplify(res.solution_expr - (2 * sp.exp(x) - sp.exp(2 * x))) == 0


def test_repeated_real_root():
    solver = SecondOrderSolver()
    x = solver.x
    res = solver.solve(1, 4, 4, "0", x0=0, y0=2, v0=1)

    assert res.success is True
    assert res.verified is True
    assert "Repeated Real" in res.root_case
    assert res.discriminant == 0
    assert res.roots == [sp.Integer(-2), sp.Integer(-2)]
    # y = (2 + 5x)*exp(-2x): y(0)=2, y'(0)=5 - 4 = 1
    assert sp.simplify(res.solution_expr - (2 + 5 * x) * sp.exp(-2 * x)) == 0


def test_complex_conjugate_roots():
    solver = SecondOrderSolver()
    x = solver.x
    res = solver.solve(1, 2, 5, "0", x0=0, y0=1, v0=0)

    assert res.success is True
    assert res.verified is True
    assert "Complex Conjugate" in res.root_case
    expected = sp.exp(-x) * (sp.cos(2 * x) + sp.Rational(1, 2) * sp.sin(2 * x))
    assert sp.simplify(sp.expand((res.solution_expr - expected).rewrite(sp.exp))) == 0


def test_non_homogeneous_forcing_polynomial_and_exponential():
    solver = SecondOrderSolver()
    res_poly = solver.solve(1, 3, 2, "4*x + 2", x0=0, y0=0, v0=1)
    assert res_poly.success is True
    assert res_poly.verified is True
    assert res_poly.particular_integral is not None

    # Resonance case: f(x) = exp(x) when r = 1 is a characteristic root.
    res_res = solver.solve(1, -3, 2, "exp(x)")
    assert res_res.success is True
    assert res_res.verified is True
    assert res_res.particular_integral is not None


@pytest.mark.parametrize(
    ("a", "b", "c", "f_x", "y0", "v0"),
    [
        (0, 2, 1, "0", None, None),
        ("abc", 2, 1, "0", None, None),
        (1, 2, 1, "import os", None, None),
        (1, 2, 1, "0", "1", ""),  # Missing y'(x0)
    ],
)
def test_second_order_invalid_inputs_fail_gracefully(a, b, c, f_x, y0, v0):
    res = SecondOrderSolver().solve(a, b, c, f_x, x0=0, y0=y0, v0=v0)
    assert res.success is False
    assert res.error_message
