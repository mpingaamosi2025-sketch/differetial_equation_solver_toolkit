import sympy as sp
from typing import Tuple
from engine.method_registry import MethodSelectionRegistry


class Classifier:
    """Classifies first-order equations as separable, linear, both, or unsupported."""

    def __init__(self):
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.dy_dx = sp.Symbol("dy/dx")

    def classify(self, eq: sp.Equality) -> dict:
        result = {
            "is_valid": False,
            "equation_type": "Unknown",
            "is_separable": False,
            "is_linear": False,
            "is_bernoulli": False,
            "is_first_order": False,
            "independent_var": self.x,
            "dependent_var": self.y,
            "method": "None",
            "details": "",
            "methods": [],
            "default_method": None,
        }

        try:
            lhs = eq.lhs
            rhs = eq.rhs
            derivative_terms = eq.atoms(sp.Derivative)
            has_dy_dx = any(
                    "dy/dx" in str(symbol) or "yPrime" in str(symbol)
                for symbol in eq.free_symbols
            ) or "dy/dx" in str(lhs) or "dy/dx" in str(rhs)
            if not derivative_terms and not has_dy_dx:
                result["details"] = "No derivative term (dy/dx or y') found in the equation."
                return result

            result["is_valid"] = True
            result["is_first_order"] = True

            linear, P_x, Q_x = self._test_linearity(lhs, rhs)
            if linear:
                result["is_linear"] = True
                result["P_x"] = P_x
                result["Q_x"] = Q_x

            bernoulli, bern_P, bern_Q, bern_n = self._test_bernoulli(lhs, rhs)
            if bernoulli:
                result["is_bernoulli"] = True
                result["bernoulli_P_x"] = bern_P
                result["bernoulli_Q_x"] = bern_Q
                result["bernoulli_n"] = bern_n
                result["P_x"] = bern_P
                result["Q_x"] = bern_Q
                result["n"] = bern_n

            if linear:
                rhs_expr = sp.expand(Q_x - P_x * self.y)
            elif str(lhs) == "dy/dx" or derivative_terms or "dy/dx" in str(lhs):
                rhs_expr = rhs
            else:
                rhs_expr = lhs
            separable, sep_P, sep_Q = self._test_separability(rhs_expr)
            if separable:
                result["is_separable"] = True
                result["separable_P_x"] = sep_P
                result["separable_Q_y"] = sep_Q
                if not linear and not bernoulli:
                    result["P_x"] = sep_P
                result["Q_y"] = sep_Q

            if bernoulli and separable:
                result["equation_type"] = "First-Order Bernoulli and Separable Ordinary Differential Equation"
                result["method"] = "Bernoulli Substitution"
                result["details"] = f"The equation is Bernoulli with n = {bern_n} and is also separable."
            elif bernoulli:
                result["equation_type"] = "First-Order Bernoulli Ordinary Differential Equation"
                result["method"] = "Bernoulli Substitution"
                result["details"] = f"The equation is in Bernoulli form with n = {bern_n}."
            elif linear and separable:
                result["equation_type"] = "First-Order Linear and Separable Ordinary Differential Equation"
                result["method"] = "Separation of Variables"
                result["details"] = "The equation is linear and also separable."
            elif linear:
                result["equation_type"] = "First-Order Linear Ordinary Differential Equation"
                result["method"] = "Integrating Factor Method"
                result["details"] = "The equation has the form dy/dx + P(x)y = Q(x)."
            elif separable:
                result["equation_type"] = "First-Order Separable Ordinary Differential Equation"
                result["method"] = "Separation of Variables"
                result["details"] = "Equation successfully verified as separable into P(x) * Q(y)."
            else:
                result["equation_type"] = "First-Order Ordinary Differential Equation"
                result["method"] = "Unsupported (Requires a Non-Separable or Non-Linear Method)"
                result["details"] = "The equation is neither separable nor linear in y."

            classifications = ["First-Order ODE"]
            if separable:
                classifications.append("Separable")
            if linear:
                classifications.append("First-Order Linear")
            if bernoulli:
                classifications.append("Bernoulli")
            if not (separable or linear or bernoulli):
                classifications.append("Unsupported")
            result["classifications"] = classifications

            registry = MethodSelectionRegistry()
            if separable:
                registry.register("Separation of Variables", 70, "separable")
            if linear:
                registry.register("Integrating Factor Method", 60, "linear")
            if bernoulli:
                registry.register("Bernoulli Substitution", 100, "bernoulli")
            result["methods"] = registry.applicable_names()
            result["method_registry"] = registry
            result["default_method"] = registry.select()
        except Exception as exc:
            result["is_valid"] = False
            result["details"] = f"Error during classification: {exc}"

        return result

    def _test_linearity(self, lhs: sp.Expr, rhs: sp.Expr) -> Tuple[bool, sp.Expr, sp.Expr]:
        residual = sp.expand(lhs - rhs)
        if self.dy_dx not in residual.free_symbols:
            return False, None, None

        expanded = residual
        y_coeff = sp.simplify(expanded.coeff(self.y))
        remaining = sp.expand(expanded - self.dy_dx - y_coeff * self.y)

        if remaining.has(self.y) or y_coeff.has(self.y):
            return False, None, None
        if not y_coeff.free_symbols.isdisjoint({self.y}):
            return False, None, None
        if not remaining.free_symbols.isdisjoint({self.y}):
            return False, None, None

        derivative_coeff = sp.simplify(expanded.coeff(self.dy_dx))
        if derivative_coeff != 1:
            return False, None, None

        P_x = sp.simplify(y_coeff)
        Q_x = sp.simplify(-remaining)
        return True, P_x, Q_x

    def _test_bernoulli(self, lhs: sp.Expr, rhs: sp.Expr) -> tuple:
        Y = sp.Symbol("Y", real=True)
        residual = sp.expand(lhs - rhs).subs(self.y, Y)
        if self.dy_dx not in residual.free_symbols:
            return False, None, None, None

        y_coeff = sp.simplify(residual.coeff(Y))
        remaining = sp.expand(residual - self.dy_dx - y_coeff * Y)
        if not remaining.has(Y):
            return False, None, None, None

        try:
            factored_term = sp.factor(remaining, Y)
            n = factored_term.as_powers_dict().get(Y)
        except (NotImplementedError, ValueError, TypeError):
            n = None
        if n is None:
            try:
                poly = sp.Poly(remaining, Y)
                terms = poly.terms()
                if len(terms) != 1:
                    return False, None, None, None
                n = sp.Rational(terms[0][0][0])
            except (sp.PolynomialError, ValueError, TypeError):
                return False, None, None, None

        if n == 0 or n == 1 or n.is_number is not True:
            return False, None, None, None
        coefficient_n = sp.simplify(remaining / Y**n)
        if coefficient_n.has(Y):
            return False, None, None, None
        try:
            if sp.simplify(coefficient_n * Y**n - remaining) != 0:
                return False, None, None, None
        except (NotImplementedError, ValueError, TypeError):
            return False, None, None, None

        P_x = sp.simplify(y_coeff)
        Q_x = sp.simplify(-coefficient_n)
        if P_x.has(Y) or Q_x.has(Y):
            return False, None, None, None
        if P_x.free_symbols.isdisjoint({Y}) and Q_x.free_symbols.isdisjoint({Y}):
            return True, P_x, Q_x, sp.simplify(n)
        return False, None, None, None

    def _test_separability(self, expr: sp.Expr) -> Tuple[bool, sp.Expr, sp.Expr]:
        Y = sp.Symbol("Y", real=True)
        expr_Y = expr.subs(self.y, Y)
        if expr_Y == 0:
            return True, sp.Integer(0), sp.Integer(1)
        if not expr_Y.has(Y):
            return True, sp.simplify(expr_Y), sp.Integer(1)
        if not expr_Y.has(self.x):
            return True, sp.Integer(1), expr_Y
        try:
            sep_res = sp.separatevars(expr_Y, symbols=[self.x, Y], dict=True)
            if sep_res and isinstance(sep_res, dict):
                p_val = sep_res.get(self.x, 1)
                q_val = sep_res.get(Y, 1)
                coeff = sep_res.get("coeff", 1)
                P_x = sp.simplify(coeff * p_val)
                Q_y = sp.simplify(q_val)
                if (
                    P_x.free_symbols.isdisjoint({Y})
                    and Q_y.free_symbols.isdisjoint({self.x})
                    and sp.simplify(expr_Y - P_x * Q_y) == 0
                ):
                    return True, P_x, Q_y
        except Exception:
            pass

        return False, None, None
