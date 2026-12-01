import sympy as sp
import pytest

from engine.bernoulli_solver import BernoulliSolver
from engine.linear_solver import FirstOrderLinearSolver
from engine.math_renderer import MathRenderer
from engine.separable_solver import SeparableSolver
from engine.step_generator import StepGenerator


def test_sympy_integral_is_converted_to_latex():
    renderer = MathRenderer()
    x = sp.Symbol("x")

    latex = renderer.to_latex(sp.Integral(sp.sin(x), x))

    assert r"\int" in latex
    assert r"\sin" in latex


@pytest.mark.parametrize(
    ("expression", "latex_fragment"),
    [
        ("integral(sin(x), x)", r"\int"),
        ("(x**2)/2", r"\frac"),
        ("x**3", "^{3}"),
        ("sin(x)", r"\sin"),
        ("sqrt(x)", r"\sqrt"),
        ("log(x)", r"\log"),
        ("alpha + pi", r"\alpha"),
        ("x_1**2", "x_{1}"),
    ],
)
def test_string_expressions_are_converted_to_latex(expression, latex_fragment):
    assert latex_fragment in MathRenderer().to_latex(expression)


@pytest.mark.parametrize(
    "expression",
    [
        sp.Integral(sp.sin(sp.Symbol("x")), sp.Symbol("x")),
        "integral(sin(x), x)",
        "(x**2)/2",
        "x**3",
        "sin(x)",
    ],
)
def test_mathtext_renders_supported_expressions(expression):
    result = MathRenderer().render(expression)

    assert result.rendered is True
    assert result.image_data.startswith(b"\x89PNG")


def test_derivative_and_custom_sine_steps_render():
    renderer = MathRenderer()
    derivative = renderer.render("Derivative(y(x), x)")
    steps, _, success = SeparableSolver().solve("dy/dx = sin(x)")
    rendered_steps = [
        renderer.render(step.expression, latex=step.rendered_expression)
        for step in steps[2:]
    ]

    assert success is True
    assert derivative.rendered is True
    assert all(result.rendered for result in rendered_steps)


def test_unsupported_latex_returns_a_clear_fallback():
    result = MathRenderer().render("x", latex=r"\unsupportedcommand{x}")

    assert result.rendered is False
    assert "could not be rendered" in result.fallback_text
    assert "x" in result.fallback_text


@pytest.mark.parametrize("expression", [None, "", "sin(", "__import__('os')"])
def test_missing_or_invalid_expressions_do_not_crash(expression):
    result = MathRenderer().render(expression)

    assert result.rendered is False
    assert "could not be rendered" in result.fallback_text


def test_sine_equation_keeps_a_verified_five_step_derivation():
    steps, answer, success = SeparableSolver().solve("dy/dx = sin(x)")
    formatted = StepGenerator().format_steps(steps)

    assert success is True
    assert len(steps) == 5
    assert [step.title for step in steps] == [
        "Given Equation",
        "Separate the Variables",
        "Integrate Both Sides",
        "Evaluate the Integrals",
        "Verify the Solution",
    ]
    assert "dy/dx" in steps[0].expression
    assert r"\int" in formatted[2]["rendered_expression"]
    assert r"\mathrm{d}y" in formatted[2]["rendered_expression"]
    assert r"- \cos" in formatted[3]["rendered_expression"]
    assert r"\frac{d}{dx}" in formatted[4]["rendered_expression"]
    assert "cos" in answer


def test_renderer_fallback_does_not_change_solver_success(monkeypatch):
    steps, answer, success = SeparableSolver().solve("dy/dx = sin(x)")
    renderer = MathRenderer()

    def fail_render(*args, **kwargs):
        raise ValueError("unsupported MathText")

    monkeypatch.setattr(renderer, "_render_latex", fail_render)
    rendered = renderer.render(steps[0].expression)

    assert success is True
    assert "cos" in answer
    assert rendered.rendered is False


@pytest.mark.parametrize(
    ("solver_type", "equation", "step_title"),
    [
        (SeparableSolver, "dy/dx = x/y", "Integrate Both Sides"),
        (
            FirstOrderLinearSolver,
            "dy/dx + 2*y = exp(x)",
            "Calculate the Integrating Factor",
        ),
        (
            BernoulliSolver,
            "dy/dx + y = x*y**2",
            "Introduce the Substitution",
        ),
    ],
)
def test_existing_solver_steps_render_as_mathtext(solver_type, equation, step_title):
    steps, _, success = solver_type().solve(equation)
    renderer = MathRenderer()

    assert success is True
    for step in steps:
        renderer.to_latex(step.expression)
    representative_step = next(step for step in steps if step.title == step_title)
    result = renderer.render(representative_step.expression)

    assert result.rendered is True
