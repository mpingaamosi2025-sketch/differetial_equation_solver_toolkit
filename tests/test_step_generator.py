import pytest
from engine.bernoulli_solver import BernoulliSolver
from engine.linear_solver import FirstOrderLinearSolver
from engine.math_renderer import MathRenderer
from engine.separable_solver import SeparableSolver
from engine.step_generator import StepGenerator


def test_step_generator():
    solver = SeparableSolver()
    generator = StepGenerator()
    
    steps, _, success = solver.solve("dy/dx = 2*x*y")
    assert success is True
    
    formatted = generator.format_steps(steps)
    assert isinstance(formatted, list)
    assert len(formatted) == len(steps)
    assert "step_number" in formatted[0]
    assert "title" in formatted[0]
    assert "explanation" in formatted[0]


@pytest.mark.parametrize(
    ("solver_type", "equation"),
    [
        (SeparableSolver, "dy/dx = x/y"),
        (SeparableSolver, "dy/dx = sin(x)"),
        (FirstOrderLinearSolver, "dy/dx + 2*y = exp(x)"),
        (BernoulliSolver, "dy/dx + y = x*y**2"),
    ],
)
def test_prepare_steps_populates_latex_for_every_solver(solver_type, equation):
    steps, _, success = solver_type().solve(equation)
    renderer = MathRenderer()

    prepared = StepGenerator().prepare_steps(steps)

    assert success is True
    assert prepared is steps
    assert all(step.rendered_expression for step in prepared)
    assert all(
        renderer.render(
            step.expression,
            latex=step.rendered_expression,
        ).rendered
        for step in prepared
    )
