import sympy as sp
from typing import List
from models.solution_step import SolutionStep

class StepGenerator:
    """
    Coordinates step generation and formatting for presentation in the UI.
    """
    def __init__(self):
        pass

    def format_steps(self, steps: List[SolutionStep]) -> List[dict]:
        """
        Converts a list of SolutionStep objects into dictionaries for UI consumption.
        """
        return [step.to_dict() for step in steps]
