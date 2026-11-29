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
