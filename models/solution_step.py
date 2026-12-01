from typing import Optional


class SolutionStep:
    """
    Represents a single step in the differential equation solution process.
    Contains step number, title, mathematical expression, English explanation, and reason.
    """
    def __init__(
        self,
        step_number: int,
        title: str,
        expression: str,
        explanation: str,
        reason: str,
        operation: str = "",
        result: str = "",
        mathematical_rule: str = "",
        rendered_expression: Optional[str] = None,
    ):
        self.step_number = step_number
        self.title = title
        self.expression = expression
        self.explanation = explanation
        self.reason = reason
        self.operation = operation
        self.result = result
        self.mathematical_rule = mathematical_rule
        self.rendered_expression = rendered_expression

    def __repr__(self) -> str:
        return f"SolutionStep(step={self.step_number}, title='{self.title}', expr='{self.expression}')"

    def to_dict(self) -> dict:
        return {
            "step_number": self.step_number,
            "title": self.title,
            "expression": self.expression,
            "explanation": self.explanation,
            "reason": self.reason,
            "operation": self.operation,
            "result": self.result,
            "mathematical_rule": self.mathematical_rule,
            "rendered_expression": self.rendered_expression,
        }
