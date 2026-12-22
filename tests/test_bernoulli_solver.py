import sympy as sp
import pytest

from engine.bernoulli_solver import BernoulliSolver
from engine.classifier import Classifier
from engine.math_renderer import MathRenderer
from engine.parser import Parser
from engine.verifier import Verifier


EXAMPLES = [
    (
        "dy/dx + y = x*y**2",
        sp.Integer(1),
        sp.Symbol("x", real=True),
        sp.Integer(2),
    ),
    (
        "dy/dx + 2*y = y**2",
        sp.Integer(2),
        sp.Integer(1),
        sp.Integer(2),
    ),
    (
        "dy/dx + x*y = x*y**3",
        sp.Symbol("x", real=True),
        sp.Symbol("x", real=True),
        sp.Integer(3),
    ),
    (
        "dy/dx - y = x*y**2",
        sp.Integer(-1),
        sp.Symbol("x", real=True),
        sp.Integer(2),
    ),
    (
        "dy/dx + 3*y = x*sqrt(y)",
        sp.Integer(3),
        sp.Symbol("x", real=True),
        sp.Rational(1, 2),
    ),
]


@pytest.mark.parametrize(("equation", "P_x", "Q_x", "n"), EXAMPLES)
def test_classifies_bernoulli_parameters(equation, P_x, Q_x, n):
    parser = Parser()
    result = Classifier().classify(parser.parse_equation(equation)[0])

    assert result["is_bernoulli"] is True
    assert result["is_linear"] is False
    assert result["bernoulli_P_x"] == P_x
    assert result["bernoulli_Q_x"] == Q_x
    assert result["bernoulli_n"] == n
    assert "Bernoulli Substitution" in result["methods"]
    # Only dy/dx + 2*y = y**2 and dy/dx + x*y = x*y**3 are mathematically separable.
    expected_separable = equation in {"dy/dx + 2*y = y**2", "dy/dx + x*y = x*y**3"}
    assert ("Separation of Variables" in result["methods"]) is expected_separable
    assert result["default_method"] == "Bernoulli Substitution"


@pytest.mark.parametrize(("equation", "P_x", "Q_x", "n"), EXAMPLES)
def test_derivation_transforms_integrates_and_back_substitutes(
    equation, P_x, Q_x, n
):
    solver = BernoulliSolver()
    steps, solution, success = solver.solve(equation)
    step_by_title = {step.title: step for step in steps}
    x = sp.Symbol("x", real=True)
    exponent = 1 - n
    transformed_P = sp.simplify(exponent * P_x)
    transformed_Q = sp.simplify(exponent * Q_x)
    integrating_factor = sp.simplify(
        sp.exp(sp.integrate(transformed_P, x))
    )
    transformed_step = step_by_title[
        "Obtain the First-Order Linear Equation"
    ]
    parsed_transformed = sp.sympify(
        transformed_step.expression,
        locals={
            "Eq": sp.Eq,
            "Derivative": sp.Derivative,
            "v": sp.Function("v"),
            "x": x,
        },
        evaluate=False,
    )
    v = sp.Function("v")(x)
    expected_transformed = sp.Eq(
        sp.Derivative(v, x) + transformed_P * v,
        transformed_Q,
        evaluate=False,
    )

    assert success is True
    assert [
        step.step_number for step in steps if step.step_number <= 12
    ] == list(range(1, 13))
    assert "v = y" in step_by_title["Introduce the Substitution"].expression
    assert "Derivative" in step_by_title["Differentiate the Substitution"].result
    assert sp.simplify(parsed_transformed.lhs - expected_transformed.lhs) == 0
    assert sp.simplify(parsed_transformed.rhs - expected_transformed.rhs) == 0
    assert str(integrating_factor) in step_by_title[
        "Calculate the Integrating Factor"
    ].result
    assert "Integral" in step_by_title["Integrate Both Sides"].expression
    assert step_by_title["Substitute Back"].result
    assert "Or(Eq(y(x), 0)" in solution
    assert Verifier().verify(equation, solution)[0] is True


def test_required_bernoulli_derivation_has_twelve_named_steps():
    steps, _, success = BernoulliSolver().solve("dy/dx + y = x*y**2")

    assert success is True
    assert [step.title for step in steps[:12]] == [
        "Identify the Bernoulli Equation",
        "Identify P(x), Q(x), and n",
        "Introduce the Substitution",
        "Differentiate the Substitution",
        "Divide by y^n",
        "Obtain the First-Order Linear Equation",
        "Calculate the Integrating Factor",
        "Multiply by the Integrating Factor",
        "Integrate Both Sides",
        "Solve for the Substituted Variable",
        "Substitute Back",
        "Verify the Final Solution",
    ]


def test_zero_solution_is_part_of_answer_and_verified():
    equation = "dy/dx + y = x*y**2"
    steps, solution, success = BernoulliSolver().solve(equation)

    assert success is True
    assert "Eq(y(x), 0)" in solution
    assert Verifier().verify(equation, solution)[0] is True
    assert "y=0 is retained" in steps[10].explanation


@pytest.mark.parametrize(
    "equation",
    [
        "dy/dx + y = x",
        "dy/dx + y = x*y",
    ],
)
def test_exponents_zero_and_one_reduce_to_linear(equation):
    result = Classifier().classify(Parser().parse_equation(equation)[0])
    steps, solution, success = BernoulliSolver().solve(equation)

    assert result["is_bernoulli"] is False
    assert result["is_linear"] is True
    assert success is True
    assert steps[0].title == "Reduce to a Linear Equation"
    assert Verifier().verify(equation, solution)[0] is True


def test_initial_value_problem_applies_constant_and_verifies():
    equation = "dy/dx + y = x*y**2; y(0)=1"
    steps, solution, success = BernoulliSolver().solve(equation)

    assert success is True
    assert any(step.title == "Substitute Back" for step in steps)
    assert any(step.title == "Apply Initial Condition" for step in steps)
    assert "C" not in solution
    assert Verifier().verify(equation, solution)[0] is True


def test_zero_initial_value_selects_zero_solution():
    equation = "dy/dx + y = x*y**2; y(0)=0"
    steps, solution, success = BernoulliSolver().solve(equation)

    assert success is True
    assert solution == "Eq(y(x), 0)"
    assert any(step.title == "Apply the Zero Initial Condition" for step in steps)
    assert Verifier().verify(equation, solution)[0] is True


def test_fractional_power_reports_real_domain_restriction():
    equation = "dy/dx + 3*y = x*sqrt(y)"
    steps, solution, success = BernoulliSolver().solve(equation)

    assert success is True
    assert "Eq(y(x), 0)" in solution
    assert ">= 0" in steps[-1].explanation
    assert Verifier().verify(equation, solution)[0] is True


def test_unsupported_bernoulli_shapes_are_not_misclassified():
    parser = Parser()
    classifier = Classifier()
    for equation in (
        "dy/dx + y = y**x",
        "dy/dx + y = y**sin(x)",
        "dy/dx + y = sin(y)",
        "dy/dx + y**2 = x*y**3",
    ):
        result = classifier.classify(parser.parse_equation(equation)[0])
        assert result["is_bernoulli"] is False


@pytest.mark.parametrize(
    "equation",
    ["", "dy/dx =", "not an equation", "dy/dx + y = y**x"],
)
def test_invalid_or_unsupported_equation_fails_clearly(equation):
    steps, answer, success = BernoulliSolver().solve(equation)

    assert success is False
    assert steps
    assert "Error" in answer or "Unsupported" in answer


def test_all_bernoulli_steps_have_renderable_mathtext():
    renderer = MathRenderer()
    steps, solution, success = BernoulliSolver().solve(
        "dy/dx + 3*y = x*sqrt(y)"
    )

    assert success is True
    for step in steps:
        assert step.rendered_expression
    for step in (steps[3], steps[8], steps[10]):
        result = renderer.render(step.expression, latex=step.rendered_expression)
        assert result.rendered, (step.title, result.fallback_text)
    final_answer = renderer.render(solution)
    assert final_answer.rendered


def test_classifier_accepts_a_sum_in_q_of_x():
    equation = "dy/dx + y = (x+exp(x))*y**2"
    result = Classifier().classify(Parser().parse_equation(equation)[0])

    assert result["is_bernoulli"] is True
    x = sp.Symbol("x", real=True)
    assert sp.simplify(result["bernoulli_Q_x"] - (x + sp.exp(x))) == 0
