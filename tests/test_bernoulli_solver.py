import sympy as sp
import pytest

from engine.parser import Parser
from engine.classifier import Classifier
from engine.bernoulli_solver import BernoulliSolver
from engine.method_registry import MethodSelectionRegistry
from engine.verifier import Verifier


@pytest.mark.parametrize(
    "equation",
    [
        "dy/dx + y = x*y**2",
        "dy/dx + 2*y = y**2",
        "dy/dx + x*y = x*y**3",
        "dy/dx - y = x*y**2",
        "dy/dx + 3*y = x*y**(1/2)",
    ],
)
def test_supported_bernoulli_examples(equation):
    solver = BernoulliSolver()
    steps, solution, success = solver.solve(equation)

    assert success is True
    assert len(steps) >= 9
    assert "y" in solution
    assert any(step.title == "Substitute Back" for step in steps)
    assert Verifier().verify(equation, solution)[0] is True


@pytest.mark.parametrize(
    ("equation", "P_x", "Q_x", "n"),
    [
        ("dy/dx + y = x*y**2", sp.Integer(1), sp.Symbol("x", real=True), sp.Integer(2)),
        ("dy/dx + 2*y = y**2", sp.Integer(2), sp.Integer(1), sp.Integer(2)),
        ("dy/dx + x*y = x*y**3", sp.Symbol("x", real=True), sp.Symbol("x", real=True), sp.Integer(3)),
        ("dy/dx - y = x*y**2", sp.Integer(-1), sp.Symbol("x", real=True), sp.Integer(2)),
        ("dy/dx + 3*y = x*y**(1/2)", sp.Integer(3), sp.Symbol("x", real=True), sp.Rational(1, 2)),
    ],
)
def test_bernoulli_classification_and_coefficients(equation, P_x, Q_x, n):
    parser = Parser()
    classifier = Classifier()
    parsed, _, _ = parser.parse_equation(equation)
    result = classifier.classify(parsed)

    assert result["is_valid"] is True
    assert result["is_bernoulli"] is True
    assert result["P_x"] == P_x
    assert result["Q_x"] == Q_x
    assert result["n"] == n
    assert "Bernoulli Substitution" in result["methods"]
    assert result["default_method"] == "Bernoulli Substitution"


def test_substitution_and_transformation_steps():
    steps, solution, success = BernoulliSolver().solve("dy/dx + y = x*y**2")
    titles = [step.title for step in steps]

    assert success is True
    assert "Introduce the Substitution" in titles
    assert "Differentiate the Substitution" in titles
    assert "Transform into a Linear Equation" in titles
    assert "Calculate the Integrating Factor" in titles
    assert "Substitute Back" in titles
    assert "C" in solution


def test_special_zero_solution_is_reported():
    steps, solution, success = BernoulliSolver().solve("dy/dx + y = x*y**2")
    assert success is True
    assert any(step.title == "Special Solution" and "y = 0" in step.expression for step in steps)

    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)
    dy_dx = sp.diff(sp.Integer(0), x)
    residual = sp.simplify(dy_dx + y - x*y**2).subs(y, 0)
    assert residual == 0


def test_initial_value_problem():
    steps, solution, success = BernoulliSolver().solve(
        "dy/dx + y = x*y**2; y(0)=1"
    )
    assert success is True
    assert any(step.title == "Apply Initial Condition" for step in steps)
    assert "C" not in solution
    assert Verifier().verify("dy/dx + y = x*y**2", solution)[0] is True


def test_method_registry():
    registry = MethodSelectionRegistry()
    registry.register("Separation of Variables", 70, "separable")
    registry.register("Bernoulli Substitution", 100, "bernoulli")

    assert registry.applicable_names() == [
        "Bernoulli Substitution",
        "Separation of Variables",
    ]
    assert registry.select() == "Bernoulli Substitution"
    assert registry.solver_key("Separation of Variables") == "separable"
    with pytest.raises(ValueError):
        registry.select("Integrating Factor Method")


@pytest.mark.parametrize(
    "equation",
    [
        "dy/dx + y = y",
        "dy/dx + y = y**1",
        "dy/dx + y = y**x",
        "dy/dx + y = y**sin(x)",
        "dy/dx + y = sin(y)",
    ],
)
def test_unsupported_bernoulli_shapes(equation):
    parser = Parser()
    classifier = Classifier()
    parsed, _, _ = parser.parse_equation(equation)
    result = classifier.classify(parsed)
    assert result["is_bernoulli"] is False


@pytest.mark.parametrize("equation", ["", "dy/dx =", "not an equation"])
def test_invalid_input(equation):
    steps, final_answer, success = BernoulliSolver().solve(equation)
    assert success is False
    assert "Error" in final_answer or "Unsupported" in final_answer
