import sympy as sp
import pytest

from engine.parser import Parser
from engine.classifier import Classifier
from engine.linear_solver import FirstOrderLinearSolver
from engine.verifier import Verifier


@pytest.mark.parametrize(
    "equation",
    [
        "dy/dx + 2*y = exp(x)",
        "dy/dx + 3*y = 6",
        "dy/dx - 2*y = x",
        "dy/dx + x*y = x",
        "dy/dx + 2*x*y = x",
    ],
)
def test_supported_linear_examples(equation):
    solver = FirstOrderLinearSolver()
    steps, solution, success = solver.solve(equation)

    assert success is True
    assert len(steps) >= 5
    assert "y" in solution
    assert Verifier().verify(equation, solution)[0] is True


def test_linear_classification_and_integrating_factor():
    parser = Parser()
    classifier = Classifier()
    eq, _, _ = parser.parse_equation("dy/dx + 2*y = exp(x)")

    result = classifier.classify(eq)
    assert result["is_valid"] is True
    assert result["is_linear"] is True
    assert result["is_separable"] is False
    assert result["P_x"] == sp.Integer(2)
    assert result["Q_x"] == sp.exp(parser.x)

    steps, solution, success = FirstOrderLinearSolver().solve("dy/dx + 2*y = exp(x)")
    assert success is True
    assert any("IF = exp" in step.expression or "exp" in step.result for step in steps)
    assert "exp" in solution


def test_linear_and_separable_classification():
    parser = Parser()
    classifier = Classifier()
    eq, _, _ = parser.parse_equation("dy/dx + 3*y = 6")

    result = classifier.classify(eq)
    assert result["is_linear"] is True
    assert result["is_separable"] is True
    assert "Linear and Separable" in result["equation_type"]


def test_initial_value_problem():
    parser = Parser()
    conditions = parser.parse_initial_conditions("dy/dx + 2*y = exp(x); y(0)=1")
    assert conditions == [(sp.Integer(0), sp.Integer(1))]

    steps, solution, success = FirstOrderLinearSolver().solve(
        "dy/dx + 2*y = exp(x); y(0)=1"
    )
    assert success is True
    assert "C" not in solution
    assert any(step.title == "Apply Initial Condition" for step in steps)
    assert Verifier().verify("dy/dx + 2*y = exp(x)", solution)[0] is True


def test_nonlinear_equation_is_rejected():
    solver = FirstOrderLinearSolver()
    steps, final_answer, success = solver.solve("dy/dx = y**2")

    assert success is False
    assert "Not linear" in steps[0].result or "not in linear" in steps[0].explanation
    assert "Unsupported" in final_answer


@pytest.mark.parametrize("equation", ["", "dy/dx =", "not an equation"])
def test_invalid_input(equation):
    steps, final_answer, success = FirstOrderLinearSolver().solve(equation)
    assert success is False
    assert "Error" in final_answer or "Unsupported" in final_answer
