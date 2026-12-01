import ast
from dataclasses import dataclass
from io import BytesIO
import re
from typing import Optional, Union

import sympy as sp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


MathExpression = Union[sp.Basic, str]


@dataclass(frozen=True)
class MathRenderResult:
    image_data: Optional[bytes]
    latex: Optional[str]
    fallback_text: str

    @property
    def rendered(self) -> bool:
        return self.image_data is not None


class _ExpressionBuilder:
    """Build SymPy expressions from a small, non-evaluating Python syntax subset."""

    _binary_operations = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.Pow: lambda left, right: left**right,
    }
    _unary_operations = {
        ast.UAdd: lambda value: value,
        ast.USub: lambda value: -value,
    }
    _functions = {
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "acos": sp.acos,
        "asin": sp.asin,
        "atan": sp.atan,
        "cos": sp.cos,
        "cosh": sp.cosh,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "sin": sp.sin,
        "sinh": sp.sinh,
        "sqrt": sp.sqrt,
        "tan": sp.tan,
        "tanh": sp.tanh,
    }
    _constants = {
        "E": sp.E,
        "I": sp.I,
        "nan": sp.nan,
        "oo": sp.oo,
        "pi": sp.pi,
        "zoo": sp.zoo,
    }

    def build(self, source: str) -> sp.Basic:
        source = self._normalize_differentials(source)
        parts = self._split_top_level(source, ",")
        if len(parts) > 1:
            return sp.Tuple(*(self._parse_relation(part) for part in parts))
        return self._parse_relation(source)

    def _parse_relation(self, source: str) -> sp.Basic:
        parts = self._split_top_level(source, "=")
        if len(parts) == 2:
            return sp.Eq(
                self._parse(parts[0]),
                self._parse(parts[1]),
                evaluate=False,
            )
        return self._parse(source)

    def _parse(self, source: str) -> sp.Basic:
        try:
            source = self._insert_implicit_multiplication(source)
            node = ast.parse(source.strip(), mode="eval").body
        except (SyntaxError, ValueError) as exc:
            raise ValueError("Expression is not supported for mathematical rendering.") from exc
        return self._visit(node)

    def _visit(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name):
            if node.id in self._constants:
                return self._constants[node.id]
            return sp.Symbol(node.id, real=True)
        if isinstance(node, ast.BinOp) and type(node.op) in self._binary_operations:
            return self._binary_operations[type(node.op)](
                self._visit(node.left), self._visit(node.right)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._unary_operations:
            return self._unary_operations[type(node.op)](self._visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return self._call(node.func.id, node.args)
        if isinstance(node, ast.Tuple):
            return sp.Tuple(*(self._visit(element) for element in node.elts))
        raise ValueError("Expression contains syntax that is not supported for rendering.")

    def _call(self, name: str, arguments):
        args = [self._visit(argument) for argument in arguments]
        if name in self._functions:
            return self._functions[name](*args)
        if name in ("Eq", "Equality") and len(args) == 2:
            return sp.Eq(*args, evaluate=False)
        if name in ("Or", "or"):
            return sp.Or(*args, evaluate=False)
        if name in ("Derivative", "diff") and len(args) >= 2:
            return sp.Derivative(*args, evaluate=False)
        if name in ("Integral", "integral"):
            if len(args) == 1:
                return sp.Integral(args[0])
            if len(args) == 2:
                return sp.Integral(args[0], args[1])
        if name == "y" or name == "v":
            return sp.Function(name)(*args)
        if name.isidentifier() and not name.startswith("_"):
            return sp.Function(name)(*args)
        raise ValueError("Function is not supported for mathematical rendering.")

    @staticmethod
    def _normalize_differentials(source: str) -> str:
        source = re.sub(
            r"\bd([A-Za-z])\s*/\s*dx\b",
            lambda match: f"Derivative({match.group(1)}(x), x)",
            source,
        )

        marker = "d/dx["
        while marker in source:
            start = source.index(marker)
            content_start = start + len(marker)
            depth = 1
            end = content_start
            while end < len(source) and depth:
                if source[end] == "[":
                    depth += 1
                elif source[end] == "]":
                    depth -= 1
                end += 1
            if depth:
                break
            contents = source[content_start:end - 1]
            source = (
                source[:start]
                + f"Derivative(({contents}), x)"
                + source[end:]
            )
        return source

    @staticmethod
    def _insert_implicit_multiplication(source: str) -> str:
        source = re.sub(r"(?<=[)\]])\s*(?=[A-Za-z])", "*", source)
        source = re.sub(r"(?<=[)\]])\s*(?=[(])", "*", source)
        return re.sub(r"(?<=\d)\s*(?=[A-Za-z(])", "*", source)

    @staticmethod
    def _split_top_level(source: str, delimiter: str):
        parts = []
        start = 0
        depth = 0
        for index, character in enumerate(source):
            if character in "([":
                depth += 1
            elif character in ")]":
                depth -= 1
            elif character == delimiter and depth == 0:
                parts.append(source[start:index].strip())
                start = index + 1
        parts.append(source[start:].strip())
        return parts


class MathRenderer:
    """Convert supported SymPy expressions to LaTeX and rasterize with MathText."""

    def __init__(self):
        self._expression_builder = _ExpressionBuilder()

    def to_latex(self, expression: MathExpression) -> str:
        if isinstance(expression, sp.Basic):
            symbolic_expression = expression
        elif isinstance(expression, str) and expression.strip():
            symbolic_expression = self._expression_builder.build(expression)
        else:
            raise ValueError("A non-empty mathematical expression is required.")
        return sp.latex(symbolic_expression)

    def render(
        self,
        expression: MathExpression,
        *,
        latex: Optional[str] = None,
        fontsize: float = 22,
        dpi: int = 180,
    ) -> MathRenderResult:
        source_text = expression if isinstance(expression, str) else str(expression)
        try:
            math_latex = latex if latex is not None else self.to_latex(expression)
            if not math_latex:
                raise ValueError("LaTeX expression is empty.")
            image_data = self._render_latex(math_latex, fontsize, dpi)
            return MathRenderResult(image_data, math_latex, "")
        except Exception:
            fallback_expression = source_text
            try:
                symbolic_expression = (
                    expression
                    if isinstance(expression, sp.Basic)
                    else self._expression_builder.build(expression)
                )
                fallback_expression = sp.pretty(
                    symbolic_expression,
                    use_unicode=True,
                )
            except (TypeError, ValueError, SyntaxError):
                pass
            return MathRenderResult(
                None,
                None,
                "Mathematical notation could not be rendered; showing a readable "
                f"text form instead:\n{fallback_expression}",
            )

    @staticmethod
    def _render_latex(latex: str, fontsize: float, dpi: int) -> bytes:
        width_inches = max(2.5, min(20.0, len(latex) * fontsize * 0.42 / 72))
        height_inches = max(0.9, fontsize * 2.4 / 72)
        figure = Figure(
            figsize=(width_inches, height_inches),
            dpi=dpi,
            facecolor=(1, 1, 1, 0),
        )
        FigureCanvasAgg(figure)
        figure.text(
            0.5,
            0.5,
            f"${latex}$",
            ha="center",
            va="center",
            fontsize=fontsize,
            color="#202938",
        )
        output = BytesIO()
        figure.savefig(
            output,
            format="png",
            dpi=dpi,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.16,
        )
        return output.getvalue()
