import sympy as sp
from typing import Tuple

from engine.parser import Parser


class Verifier:
    """Verify explicit and implicit solution branches by substitution."""

    def __init__(self):
        self.parser = Parser()
        self.x = self.parser.x
        self.y = self.parser.y
        self.dy_dx = sp.Symbol("dy/dx")

    def verify(self, original_eq_str: str, solution_str: str) -> Tuple[bool, str]:
        try:
            original, _, _ = self.parser.parse_equation(original_eq_str)
            solution = self.parser.parse_expression(solution_str, allow_solution=True)
            if not isinstance(solution, (sp.Equality, sp.logic.boolalg.BooleanFunction)):
                return False, "The generated solution is not a valid equality or set of branches."

            branches = solution.args if isinstance(solution, sp.Or) else (solution,)
            results = [
                self._verify_branch(original.lhs - original.rhs, branch)
                for branch in branches
            ]
            failed = [details for verified, details in results if not verified]
            if failed:
                return False, "; ".join(failed)
            if any(
                "domain" in details.lower()
                or "intervals excluding" in details.lower()
                or "exclude singular" in details.lower()
                for _, details in results
            ):
                return True, "; ".join(details for _, details in results)
            return True, "Verification successful: differentiating and substituting each solution branch gives an identity."
        except Exception as exc:
            return False, f"Verification inconclusive due to symbolic evaluation error: {exc}"

    def verify_with_ic(
        self,
        original_eq_str: str,
        solution_str: str,
        conditions=None,
    ) -> Tuple[bool, str]:
        """Verify both the ODE identity and any y(x0)=y0 initial conditions."""
        ode_ok, ode_details = self.verify(original_eq_str, solution_str)
        if not ode_ok:
            return False, ode_details

        ic_list = (
            conditions
            if conditions is not None
            else self.parser.parse_initial_conditions(original_eq_str)
        )
        if not ic_list:
            return True, ode_details

        try:
            solution = self.parser.parse_expression(solution_str, allow_solution=True)
            branches = solution.args if isinstance(solution, sp.Or) else (solution,)
            for x0, y0 in ic_list:
                matched_branch = False
                for branch in branches:
                    if not isinstance(branch, sp.Equality):
                        continue
                    if branch.lhs == self.y:
                        val = sp.simplify(branch.rhs.subs(self.x, x0) - y0)
                    elif branch.rhs == self.y:
                        val = sp.simplify(branch.lhs.subs(self.x, x0) - y0)
                    else:
                        implicit_val = (branch.lhs - branch.rhs).subs(
                            {self.y: y0, self.x: x0}
                        )
                        val = sp.simplify(implicit_val)
                    if val == 0:
                        matched_branch = True
                        break
                if not matched_branch:
                    return False, f"ODE verified, but initial condition y({x0}) = {y0} is not satisfied."
            ic_summary = ", ".join(f"y({x0}) = {y0}" for x0, y0 in ic_list)
            return True, f"{ode_details} Initial condition(s) satisfied: {ic_summary}."
        except Exception as exc:
            return False, f"Initial condition check failed: {exc}"

    def verify_second_order(
        self,
        a: sp.Expr,
        b: sp.Expr,
        c: sp.Expr,
        forcing_expr: sp.Expr,
        solution_expr: sp.Expr,
        var: sp.Symbol,
        initial_conditions=None,
    ) -> Tuple[bool, str]:
        """Verify a*y'' + b*y' + c*y = f(var) and optional (x0, y0, v0) initial conditions."""
        try:
            dy = sp.diff(solution_expr, var)
            d2y = sp.diff(dy, var)
            residual = sp.simplify(a * d2y + b * dy + c * solution_expr - forcing_expr)
            if residual != 0:
                # Try trigonometric/exponential rewrite before declaring failure.
                residual = sp.simplify(sp.expand(residual.rewrite(sp.exp)))
            if residual != 0:
                return False, f"Substitution failed: a*y'' + b*y' + c*y - f = {residual}."

            if initial_conditions is not None:
                x0, y0, v0 = initial_conditions
                if y0 is not None:
                    y_check = sp.simplify(solution_expr.subs(var, x0) - y0)
                    if y_check != 0:
                        return False, f"ODE holds, but y({x0}) = {sp.simplify(solution_expr.subs(var, x0))} != {y0}."
                if v0 is not None:
                    dy_check = sp.simplify(dy.subs(var, x0) - v0)
                    if dy_check != 0:
                        return False, f"ODE holds, but y'({x0}) = {sp.simplify(dy.subs(var, x0))} != {v0}."
                return (
                    True,
                    f"Verified by substitution: a*y'' + b*y' + c*y = f({var}) and initial conditions at {var}={x0} hold identically.",
                )

            return True, f"Verified by substitution: a*y'' + b*y' + c*y - f({var}) = 0 identically."
        except Exception as exc:
            return False, f"Second-order verification error: {exc}"

    def _verify_branch(self, equation_residual: sp.Expr, branch: sp.Expr) -> Tuple[bool, str]:
        if not isinstance(branch, sp.Equality):
            return False, f"Unsupported solution branch: {branch}"

        if branch.lhs == self.y:
            y_expr = branch.rhs
            domain_exclusions = self._domain_exclusions(equation_residual, y_expr)
            residual = equation_residual.subs(self.dy_dx, sp.diff(y_expr, self.x))
            residual = sp.simplify(residual.subs(self.y, y_expr))
        elif branch.rhs == self.y:
            y_expr = branch.lhs
            domain_exclusions = self._domain_exclusions(equation_residual, y_expr)
            residual = equation_residual.subs(self.dy_dx, sp.diff(y_expr, self.x))
            residual = sp.simplify(residual.subs(self.y, y_expr))
        else:
            implicit = branch.lhs - branch.rhs
            derivative = sp.Derivative(self.y, self.x)
            differentiated = sp.diff(implicit, self.x)
            derivatives = sp.solve(differentiated, derivative)
            if not derivatives:
                return False, f"Could not implicitly differentiate solution branch {branch}."
            residual = equation_residual.subs(self.dy_dx, derivatives[0])
            domain_exclusions = []

        if residual == 0:
            if domain_exclusions:
                return True, (
                    "Verified on intervals excluding singular point(s): "
                    + ", ".join(domain_exclusions)
                )
            return True, "Verified."

        if isinstance(residual, sp.Piecewise):
            excluded = []
            valid_piecewise = True
            for value, condition in residual.args:
                if sp.simplify(value) == 0:
                    continue
                if value.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                    excluded.append(str(condition))
                    continue
                valid_piecewise = False
                break
            if valid_piecewise and excluded:
                return True, (
                    "Verified wherever the equation is defined; exclude singular set(s): "
                    + ", ".join(excluded)
                )

        abs_terms = list(residual.atoms(sp.Abs))
        if abs_terms:
            positive_residual = residual
            conditions = []
            for absolute in abs_terms:
                positive_residual = positive_residual.xreplace({absolute: absolute.args[0]})
                conditions.append(f"{absolute.args[0]} >= 0")
            if sp.simplify(positive_residual) == 0:
                return True, f"Verified on domain where {' and '.join(conditions)}."

        return False, f"Verification failed for {branch}; residual is {residual}."

    def _domain_exclusions(self, equation_residual, solution):
        exclusions = set()
        expressions = (equation_residual, solution)
        for expression in expressions:
            try:
                denominator = sp.denom(sp.together(expression))
                if denominator != 1 and not denominator.has(self.y):
                    exclusions.update(
                        str(root)
                        for root in sp.solve(denominator, self.x)
                    )
            except (NotImplementedError, ValueError):
                pass
        try:
            singularities = sp.singularities(solution, self.x)
            if isinstance(singularities, sp.FiniteSet):
                exclusions.update(str(point) for point in singularities)
        except (NotImplementedError, ValueError):
            pass
        return sorted(exclusions)
