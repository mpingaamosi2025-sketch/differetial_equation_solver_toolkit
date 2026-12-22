"""Unit tests for Part A upgrades: separable IVPs, general+particular output, leading coeffs, IC verification."""

import sympy as sp

from engine.bernoulli_solver import BernoulliSolver
from engine.classifier import Classifier
from engine.linear_solver import FirstOrderLinearSolver
from engine.parser import Parser
from engine.separable_solver import SeparableSolver
from engine.verifier import Verifier


def test_separable_ivp_returns_both_general_and_particular():
    solver = SeparableSolver()
    res = solver.solve_detailed("dy/dx = 2*x*y; y(0)=3")

    assert res.success is True
    assert res.verified is True
    assert "C" in res.general_solution
    assert res.particular_solution is not None
    assert "C" not in res.particular_solution

    x = sp.Symbol("x", real=True)
    parsed = Parser().parse_expression(res.particular_solution, allow_solution=True)
    assert sp.simplify(parsed.rhs - 3 * sp.exp(x**2)) == 0


def test_separable_x_only_ivp():
    solver = SeparableSolver()
    res = solver.solve_detailed("dy/dx = sin(x); y(0)=2")

    assert res.success is True
    assert res.verified is True
    x = sp.Symbol("x", real=True)
    parsed = Parser().parse_expression(res.particular_solution, allow_solution=True)
    assert sp.simplify(parsed.rhs - (3 - sp.cos(x))) == 0


def test_linear_ivp_preserves_general_and_particular_and_verifies_ic():
    solver = FirstOrderLinearSolver()
    res = solver.solve_detailed("dy/dx + 2*y = exp(x); y(0)=1")

    assert res.success is True
    assert res.verified is True
    assert "C" in res.general_solution
    assert res.particular_solution is not None
    assert "y(0) = 1" in res.verification_details


def test_bernoulli_ivp_preserves_general_and_particular():
    solver = BernoulliSolver()
    res = solver.solve_detailed("dy/dx + y = x*y**2; y(0)=1")

    assert res.success is True
    assert res.verified is True
    assert "C" in res.general_solution
    assert res.particular_solution is not None
    assert "C" not in res.particular_solution


def test_non_unit_leading_coefficient_normalized():
    parser = Parser()
    classifier = Classifier()

    eq1, _, _ = parser.parse_equation("2*dy/dx + 4*y = 6")
    cls1 = classifier.classify(eq1)
    assert cls1["is_linear"] is True
    assert cls1["P_x"] == sp.Integer(2)
    assert cls1["Q_x"] == sp.Integer(3)

    res = FirstOrderLinearSolver().solve_detailed("2*dy/dx + 4*y = 6; y(0)=2")
    assert res.success is True
    assert res.verified is True

    eq2, _, _ = parser.parse_equation("x*dy/dx + y = x")
    cls2 = classifier.classify(eq2)
    assert cls2["is_linear"] is True


def test_verifier_detects_wrong_initial_condition():
    verifier = Verifier()
    # y(x) = 5*exp(x**2) satisfies dy/dx = 2*x*y, but NOT y(0) = 3.
    ok, details = verifier.verify_with_ic("dy/dx = 2*x*y; y(0)=3", "Eq(y(x), 5*exp(x**2))")
    assert ok is False
    assert "initial condition" in details.lower()
