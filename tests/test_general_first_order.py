import sympy as sp
import pytest

from engine.classifier import Classifier
from engine.parser import Parser
from engine.separable_solver import SeparableSolver
from engine.verifier import Verifier


@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        ("dy/dx = sin(x)", "C - cos(x)"),
        ("dy/dx = cos(x)", "C + sin(x)"),
        ("dy/dx = exp(x)", "C + exp(x)"),
        ("dy/dx = x**2", "C + x**3/3"),
        ("dy/dx = 5", "C + 5*x"),
        ("dy/dx = 1/x", "C + log(abs(x))"),
        ("dy/dx = y", "C*exp(x)"),
        ("dy/dx = x*y", "C*exp(x**2/2)"),
        ("dy/dx = x*(1+y**2)", "tan(x**2/2 + C)"),
    ],
)
def test_separable_solutions_are_symbolically_equivalent(equation, expected):
    parser = Parser()
    steps, answer, success = SeparableSolver().solve(equation)

    assert success is True
    actual = parser.parse_expression(answer, allow_solution=True)
    expected_rhs = parser.parse_expression(expected)
    assert isinstance(actual, sp.Equality)
    assert sp.simplify(actual.rhs - expected_rhs) == 0
    assert Verifier().verify(equation, answer)[0] is True


def test_x_only_solution_has_operation_based_derivation():
    steps, answer, success = SeparableSolver().solve("dy/dx = sin(x)")
    titles = [step.title for step in steps]

    assert success is True
    assert titles == [
        "Identify the First-Order ODE",
        "Recognize x-Only Right-Hand Side",
        "Rewrite in Differential Form",
        "Integrate Both Sides",
        "Evaluate the Integral",
        "Introduce the Integration Constant",
        "Present the General Solution",
        "Verify by Differentiation",
    ]
    assert all(step.operation and step.result and step.mathematical_rule for step in steps)
    assert "cos(x)" in answer


def test_separable_constant_and_zero_rhs():
    for equation, expected in [("dy/dx = 5", 5), ("dy/dx = 0", 0)]:
        steps, answer, success = SeparableSolver().solve(equation)
        assert success is True
        solution = Parser().parse_expression(answer, allow_solution=True)
        derivative = sp.diff(solution.rhs, sp.Symbol("x", real=True))
        assert sp.simplify(derivative - expected) == 0
        assert Verifier().verify(equation, answer)[0] is True


def test_lost_constant_solution_branch_is_preserved():
    steps, answer, success = SeparableSolver().solve("dy/dx = y*(y-1)")
    solution = Parser().parse_expression(answer, allow_solution=True)

    assert success is True
    assert isinstance(solution, sp.Or)
    x = sp.Symbol("x", real=True)
    C = sp.Symbol("C", real=True)
    branches = list(solution.args)
    generic_branch = next(branch for branch in branches if branch.rhs.has(x))
    assert any(branch.rhs == 0 for branch in branches)
    constants_for_one = sp.solve(sp.Eq(generic_branch.rhs, 1), C)
    assert any(
        not value.has(x)
        and sp.simplify(generic_branch.rhs.subs(C, value) - 1) == 0
        for value in constants_for_one
    )
    assert Verifier().verify("dy/dx = y*(y-1)", answer)[0] is True


def test_zero_derivative_has_constant_family():
    steps, answer, success = SeparableSolver().solve("dy/dx = 0")
    solution = Parser().parse_expression(answer, allow_solution=True)
    assert success is True
    assert solution.rhs == sp.Symbol("C", real=True)


def test_x_only_equation_classifies_multiple_applicable_methods():
    parser = Parser()
    equation, _, _ = parser.parse_equation("dy/dx = sin(x)")
    classification = Classifier().classify(equation)

    assert classification["is_first_order"] is True
    assert classification["is_separable"] is True
    assert classification["is_linear"] is True
    assert classification["classifications"] == [
        "First-Order ODE",
        "Separable",
        "First-Order Linear",
    ]
    assert "Separation of Variables" in classification["methods"]
    assert "Integrating Factor Method" in classification["methods"]


@pytest.mark.parametrize(
    "expression",
    [
        "sin(x)", "cos(x)", "tan(x)", "asin(x)", "acos(x)", "atan(x)",
        "exp(x)", "log(x)", "sqrt(x)", "sinh(x)", "cosh(x)", "tanh(x)",
        "abs(x)", "|x|", "pi", "E", "2x", "2(x+1)", "x y",
    ],
)
def test_restricted_parser_supports_documented_math_syntax(expression):
    assert Parser().parse_expression(expression) is not None


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("sinx", "parentheses"),
        ("sin x", "parentheses"),
        ("__import__(x)", "Unsupported"),
        ("f(x)", "Unsupported"),
        ("1/0", "Division by zero"),
        ("(x+1", "syntax"),
        ("|x", "paired"),
    ],
)
def test_restricted_parser_rejects_ambiguous_or_invalid_syntax(expression, message):
    with pytest.raises(ValueError, match=message):
        Parser().parse_expression(expression)


def test_equation_with_unsupported_function_is_not_classified_as_solvable():
    parser = Parser()
    equation, _, _ = parser.parse_equation("dy/dx = sin(x*y)")
    classification = Classifier().classify(equation)

    assert classification["is_first_order"] is True
    assert classification["is_separable"] is False
    assert classification["methods"] == []


def test_malformed_equation_reports_parse_error():
    steps, answer, success = SeparableSolver().solve("dy/dx = sin(")
    assert success is False
    assert "Error" in answer
    assert steps[0].title == "Parsing Error"

