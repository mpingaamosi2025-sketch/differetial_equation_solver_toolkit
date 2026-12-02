from typing import List

from engine.math_renderer import MathRenderer
from models.solution_step import SolutionStep

class StepGenerator:
    """
    Coordinates step generation and formatting for presentation in the UI.
    """
    def __init__(self):
        self.math_renderer = MathRenderer()

    def prepare_steps(self, steps: List[SolutionStep]) -> List[SolutionStep]:
        """Ensure every step has LaTeX ready for the presentation layer."""
        for step in steps:
            if step.rendered_expression is not None:
                continue
            try:
                step.rendered_expression = self.math_renderer.to_latex(
                    step.expression
                )
            except (TypeError, ValueError, SyntaxError):
                step.rendered_expression = None
        return steps

    def format_steps(self, steps: List[SolutionStep]) -> List[dict]:
        """
        Converts a list of SolutionStep objects into dictionaries for UI consumption.
        """
        formatted_steps = []
        for step in self.prepare_steps(steps):
            formatted_steps.append(step.to_dict())
        return formatted_steps
