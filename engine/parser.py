import ast
import re
from typing import Tuple

import sympy as sp


class Parser:
    """Parse a restricted mathematical expression language into SymPy expressions."""

    _functions = {
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "sqrt": sp.sqrt,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "abs": sp.Abs,
        "Abs": sp.Abs,
    }
    _constants = {
        "pi": sp.pi,
        "E": sp.E,
        "e": sp.E,
        "C": sp.Symbol("C", real=True),
    }
    _token_pattern = re.compile(
        r"\s*(\*\*|[A-Za-z_]\w*|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[()+\-*/|,])"
    )
    _derivative_token = "__DY_DX__"

    def __init__(self):
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.yp = sp.Symbol("dy/dx")

    def parse_equation(self, eq_str: str) -> Tuple[sp.Equality, sp.Symbol, sp.Expr]:
        if not isinstance(eq_str, str) or not eq_str.strip():
            raise ValueError("Equation string cannot be empty.")

        cleaned = eq_str.strip()
        if ";" in cleaned:
            cleaned = cleaned.split(";", 1)[0].strip()
        comma_condition = re.search(r",\s*y\s*\(", cleaned, re.IGNORECASE)
        if comma_condition:
            cleaned = cleaned[:comma_condition.start()].strip()

        cleaned = re.sub(r"\by\s*'", self._derivative_token, cleaned)
        cleaned = cleaned.replace("f'(x)", self._derivative_token)
        cleaned = cleaned.replace("dy/dx", self._derivative_token)
        if cleaned.count("=") != 1:
            raise ValueError("Enter one equation using a single equals sign (=).")

        lhs_text, rhs_text = (part.strip() for part in cleaned.split("=", 1))
        if not lhs_text or not rhs_text:
            raise ValueError("Both sides of the differential equation are required.")

        lhs = self.parse_expression(lhs_text)
        rhs = self.parse_expression(rhs_text)
        return sp.Eq(lhs, rhs, evaluate=False), self.x, self.y

    def parse_expression(self, expression: str, *, allow_solution: bool = False) -> sp.Expr:
        """Parse arithmetic and whitelisted function calls without evaluating Python code."""
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Mathematical expression cannot be empty.")
        if len(expression) > 512:
            raise ValueError("Mathematical expression is too long (maximum 512 characters).")

        normalized = expression.strip().replace("^", "**")
        normalized = self._normalize_absolute_bars(normalized)
        normalized = normalized.replace("dy/dx", self._derivative_token)
        normalized = self._insert_implicit_multiplication(normalized)

        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError as exc:
            if re.search(r"\b(?:sin|cos|tan|asin|acos|atan|sinh|cosh|tanh)[xy]\b", normalized):
                raise ValueError(
                    "Function shorthand is ambiguous; use parentheses, for example sin(x)."
                ) from exc
            raise ValueError(f"Invalid mathematical syntax: {exc.msg}. Use forms such as sin(x).") from exc

        nodes = list(ast.walk(tree))
        if len(nodes) > 128:
            raise ValueError("Mathematical expression is too complex.")
        result = self._convert_node(tree.body, allow_solution=allow_solution)
        if result.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            raise ValueError("Expression is undefined, such as division by zero.")
        return result

    def _normalize_absolute_bars(self, expression: str) -> str:
        result = []
        is_open = True
        for character in expression:
            if character == "|":
                result.append("abs(" if is_open else ")")
                is_open = not is_open
            else:
                result.append(character)
        if not is_open:
            raise ValueError("Absolute-value bars must be paired.")
        return "".join(result)

    def _insert_implicit_multiplication(self, expression: str) -> str:
        tokens = []
        position = 0
        while position < len(expression):
            match = self._token_pattern.match(expression, position)
            if not match:
                raise ValueError(f"Unsupported character: {expression[position]!r}.")
            tokens.append(match.group(1))
            position = match.end()

        for index, token in enumerate(tokens):
            if token in self._functions and (index + 1 == len(tokens) or tokens[index + 1] != "("):
                raise ValueError(
                    f"Function {token} must use parentheses, for example {token}(x)."
                )
            if token not in self._functions and token not in self._constants:
                if re.fullmatch(r"[A-Za-z_]\w*", token) and token not in {
                    "x", "y", self._derivative_token, "yPrime", "Eq", "Or"
                }:
                    if any(token.startswith(name) and token[len(name):] in {"x", "y"} for name in self._functions):
                        raise ValueError(
                            f"Function shorthand {token!r} is ambiguous; use parentheses, for example sin(x)."
                        )
                    if token not in self._functions:
                        raise ValueError(f"Unsupported symbol or function {token!r}.")

        output = []
        for index, token in enumerate(tokens):
            if index:
                previous = tokens[index - 1]
                previous_is_value = (
                    previous == ")"
                    or previous == self._derivative_token
                    or previous in self._constants
                    or previous in {"x", "y", "yPrime"}
                    or re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", previous)
                )
                current_is_value = (
                    token == "("
                    or token in self._constants
                    or token in {"x", "y", "yPrime"}
                    or re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token)
                    or token in self._functions
                )
                is_function_call = previous in self._functions and token == "("
                is_y_call = previous == "y" and token == "("
                if previous_is_value and current_is_value and not is_function_call and not is_y_call:
                    output.append("*")
            output.append(token)

        return "".join(output)

    def _convert_node(self, node: ast.AST, *, allow_solution: bool) -> sp.Expr:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric constants are allowed.")
            return sp.sympify(node.value)

        if isinstance(node, ast.Name):
            if node.id == "x":
                return self.x
            if node.id == "y":
                return self.y
            if node.id in {"dy/dx", self._derivative_token, "yPrime"}:
                return sp.Symbol("dy/dx")
            if node.id in self._constants:
                return self._constants[node.id]
            if node.id in self._functions:
                raise ValueError(f"Function {node.id} must use parentheses.")
            raise ValueError(f"Unsupported symbol {node.id!r}.")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self._convert_node(node.operand, allow_solution=allow_solution)
            return operand if isinstance(node.op, ast.UAdd) else -operand

        if isinstance(node, ast.BinOp):
            left = self._convert_node(node.left, allow_solution=allow_solution)
            right = self._convert_node(node.right, allow_solution=allow_solution)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if sp.simplify(right) == 0:
                    raise ValueError("Division by zero is undefined.")
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.is_number and abs(float(right)) > 1000:
                    raise ValueError("Numeric powers with magnitude greater than 1000 are not supported.")
                return left**right
            raise ValueError("Only addition, subtraction, multiplication, division, and powers are supported.")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in mathematical functions.")
            args = [self._convert_node(arg, allow_solution=allow_solution) for arg in node.args]
            if name in self._functions:
                if len(args) != 1:
                    raise ValueError(f"Function {name} requires exactly one argument.")
                return self._functions[name](args[0])
            if name == "y":
                if len(args) != 1 or args[0] != self.x:
                    raise ValueError("The dependent variable must be written as y(x).")
                return self.y
            if allow_solution and name == "Eq" and len(args) == 2:
                return sp.Eq(args[0], args[1], evaluate=False)
            if allow_solution and name == "Or" and len(args) >= 2:
                return sp.Or(*args, evaluate=False)
            raise ValueError(f"Unsupported function {name!r}.")

        raise ValueError("Unsupported mathematical syntax.")

    def parse_initial_conditions(self, eq_str: str) -> list:
        """Parse one or more numeric y(a)=b initial conditions."""
        conditions = []
        matches = re.findall(
            r"y\s*\(\s*([^)=]+)\s*\)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
            eq_str,
            re.IGNORECASE,
        )
        for x_text, y_text in matches:
            x_value = self.parse_expression(x_text)
            y_value = self.parse_expression(y_text)
            if x_value.has(self.y) or y_value.has(self.y, self.x):
                raise ValueError("Initial conditions must use numeric values y(a)=b.")
            conditions.append((x_value, y_value))
        return conditions
