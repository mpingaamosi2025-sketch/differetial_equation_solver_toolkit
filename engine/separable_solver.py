import sympy as sp
from typing import List, Tuple

from engine.classifier import Classifier
from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep


class SeparableSolver:
    """Solve first-order equations dy/dx = f(x)g(y), including one-variable cases."""

    def __init__(self):
        self.parser = Parser()
        self.classifier = Classifier()
        self.verifier = Verifier()
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.Y = sp.Symbol("Y", real=True)

    def solve(self, eq_str: str) -> Tuple[List[SolutionStep], str, bool]:
        steps: List[SolutionStep] = []
        try:
            equation, _, _ = self.parser.parse_equation(eq_str)
        except ValueError as exc:
            steps.append(SolutionStep(
                1, "Parsing Error", eq_str,
                f"Failed to parse differential equation: {exc}",
                "Correct the equation syntax and use supported functions.",
            ))
            return steps, f"Error: {exc}", False

        classification = self.classifier.classify(equation)
        if not classification["is_valid"] or not classification["is_separable"]:
            details = classification.get("details", "The equation is not separable.")
            steps.append(SolutionStep(
                1, "Equation Classification", str(equation),
                f"Unsupported equation: {details}",
                "Use an implemented equation method or enter an explicit separable equation.",
            ))
            return steps, f"Unsupported Equation Type: {details}", False

        P_x = classification.get("separable_P_x", classification.get("P_x"))
        Q_y = classification.get("separable_Q_y", classification.get("Q_y"))
        if P_x is None or Q_y is None:
            return steps, "Classification did not provide separable factors.", False

        y_symbol = sp.Symbol("y", real=True)
        q_in_y = sp.simplify(Q_y.subs(self.Y, y_symbol))
        rhs = sp.simplify(P_x * Q_y)
        C = sp.Symbol("C", real=True)

        steps.append(self._step(
            1, "Identify the First-Order ODE", str(equation),
            "Identify the derivative dy/dx and the right-hand side F(x,y).",
            "A first-order ODE contains the first derivative and no higher derivatives.",
            "First-order ODE classification",
        ))

        if P_x == 0 or rhs == 0:
            return self._solve_zero(eq_str, equation, C, steps)

        if Q_y == 1 or not Q_y.has(self.Y):
            return self._solve_x_only(eq_str, equation, P_x, C, steps)

        steps.append(self._step(
            2, "Recognize Separable Factors", f"dy/dx = {rhs}",
            f"The right-hand side factors as f(x)g(y) = ({P_x})({Q_y}).",
            "Separate x-only and y-only factors.",
            "Product factorization",
        ))
        steps.append(self._step(
            3, "Rewrite in Differential Form",
            f"dy/dx = ({P_x})({Q_y})",
            f"Where g(y) is nonzero, multiply by dy/g(y) and by dx.",
            f"Separate variables on intervals where {Q_y} != 0.",
            "Algebraic separation; domain excludes zeros of g(y)",
        ))

        inverse_q = sp.simplify(1 / q_in_y)
        if inverse_q.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return steps, "Separation produced an undefined expression.", False
        try:
            left_integral = self._integrate_with_real_log(inverse_q, y_symbol)
            right_integral = self._integrate_with_real_log(P_x, self.x)
        except Exception as exc:
            steps.append(self._step(
                len(steps) + 1, "Integration Error", str(exc),
                f"SymPy could not evaluate a required antiderivative: {exc}",
                "The equation is separable, but this integral is not supported.",
                "Symbolic integration",
            ))
            return steps, f"Integration Error: {exc}", False

        steps.append(self._step(
            len(steps) + 1, "Integrate Both Sides",
            f"integral(1/({Q_y}), y) = integral({P_x}, x)",
            "Integrate the separated y and x factors.",
            f"{left_integral} = {right_integral}",
            "Antiderivatives of both sides",
        ))

        implicit = sp.Eq(left_integral, right_integral + C, evaluate=False)
        steps.append(self._step(
            len(steps) + 1, "Add the Integration Constant", str(implicit),
            "The antiderivative relation includes one arbitrary constant.",
            str(implicit),
            "Indefinite integration introduces an arbitrary constant",
        ))

        generic_y = None
        solved = sp.solve(implicit, y_symbol)
        if solved:
            generic_y = sp.simplify(solved[0])
            if C in generic_y.free_symbols:
                expanded_constants = sp.expand_power_exp(generic_y)
                if sp.exp(C) in expanded_constants.atoms(sp.exp):
                    generic_y = sp.simplify(
                        expanded_constants.xreplace({sp.exp(C): C}).subs(C, -C)
                    )
            general_solution = sp.Eq(self.y, generic_y, evaluate=False)
            steps.append(self._step(
                len(steps) + 1, "Rearrange to the General Solution", str(implicit),
                "Solve the integrated relation for y(x).",
                str(general_solution),
                "Algebraic rearrangement",
            ))
        else:
            general_solution = implicit
            steps.append(self._step(
                len(steps) + 1, "Present the Implicit General Solution", str(implicit),
                "The integrated relation is retained because explicit isolation of y was not obtained.",
                str(implicit),
                "Implicit solution form",
            ))

        branches = [general_solution]
        if generic_y is not None:
            branches.extend(self._singular_branches(P_x, Q_y, generic_y, C, y_symbol))
        if len(branches) > 1:
            general_solution = sp.Or(*branches, evaluate=False)
            steps.append(self._step(
                len(steps) + 1, "Check Singular Solution Branches",
                f"g(y) = {Q_y}",
                "Roots of g(y) were substituted into the original equation; any valid branches lost by division are retained.",
                str(general_solution),
                "Substitution into the original ODE before division",
            ))

        solution_text = self._format_solution(general_solution)
        verified, details = self.verifier.verify(eq_str, solution_text)
        steps.append(self._step(
            len(steps) + 1, "Verify by Differentiation",
            solution_text,
            "Differentiate each solution branch and substitute it into the original equation.",
            details,
            "Direct substitution into the original ODE",
        ))
        if not verified:
            return steps, f"Unverified solution: {solution_text}. {details}", False
        return steps, solution_text, True

    def _solve_x_only(self, eq_str, equation, integrand, C, steps):
        steps[0].title = "Given Equation"
        steps[0].explanation = "Start with the given differential equation."
        steps[0].operation = steps[0].explanation
        steps[0].result = str(equation)
        steps[0].mathematical_rule = "Given differential equation"
        steps.append(self._step(
            2, "Separate the Variables", f"dy = ({integrand}) dx",
            "The right-hand side depends only on x, so multiply by dx to write the equation in differential form.",
            f"dy = ({integrand}) dx",
            "Differential form",
        ))
        integral_step = self._step(
            3, "Integrate Both Sides",
            f"integral(dy) = integral({integrand}, x)",
            "Integrate with respect to the corresponding variable on each side.",
            f"integral(dy) = integral({integrand}, x)",
            "Indefinite integration",
        )
        integral_step.rendered_expression = (
            r"\int \mathrm{d}y = \int "
            + sp.latex(integrand)
            + r"\,\mathrm{d}x"
        )
        steps.append(integral_step)
        try:
            antiderivative = self._integrate_with_real_log(integrand, self.x)
        except Exception as exc:
            return steps, f"Integration Error: {exc}", False
        general_y = sp.simplify(antiderivative + C)
        solution = sp.Eq(self.y, general_y, evaluate=False)
        solution_display = f"y = {antiderivative} + C"
        evaluation_step = self._step(
            4, "Evaluate the Integrals", solution_display,
            (
                "The antiderivative is log(abs(x)); this formula applies on intervals that do not cross x=0."
                if antiderivative.has(sp.Abs)
                else "Evaluate the antiderivative and include the arbitrary constant."
            ),
            str(solution),
            "Symbolic integration and constant of integration",
        )
        evaluation_step.rendered_expression = (
            f"y = {sp.latex(antiderivative)} + C"
        )
        steps.append(evaluation_step)
        derivative_check = sp.Eq(
            sp.Derivative(general_y, self.x, evaluate=False),
            integrand,
            evaluate=False,
        )
        verified, details = self.verifier.verify(eq_str, str(solution))
        verification_step = self._step(
            5, "Verify the Solution", str(derivative_check),
            "Differentiate the proposed solution and compare it with the original right-hand side.",
            details,
            "Direct differentiation and substitution",
        )
        verification_step.rendered_expression = (
            r"\frac{d}{dx}\left["
            + sp.latex(general_y)
            + r"\right] = "
            + sp.latex(integrand)
        )
        steps.append(verification_step)
        if not verified:
            return steps, f"Unverified solution: {solution}. {details}", False
        return steps, str(solution), True

    def _solve_zero(self, eq_str, equation, C, steps):
        steps.append(self._step(
            2, "Recognize the Zero Right-Hand Side", "dy/dx = 0",
            "The derivative is zero, so y is constant on each solution interval.",
            "Integrate dy/dx = 0",
            "A function with zero derivative on an interval is constant",
        ))
        solution = sp.Eq(self.y, C, evaluate=False)
        steps.append(self._step(
            3, "Integrate and Present the General Solution",
            "integral(dy) = integral(0, x)",
            "Integrating gives an arbitrary constant.",
            str(solution),
            "Indefinite integration",
        ))
        verified, details = self.verifier.verify(eq_str, str(solution))
        steps.append(self._step(
            4, "Verify by Differentiation", str(solution),
            "Differentiate the constant solution and substitute it into the equation.",
            details,
            "Direct differentiation and substitution",
        ))
        if not verified:
            return steps, f"Unverified solution: {solution}. {details}", False
        return steps, str(solution), True

    def _singular_branches(self, P_x, Q_y, generic_y, C, y_symbol):
        try:
            roots = sp.solve(Q_y, self.Y)
        except (NotImplementedError, ValueError):
            return []

        branches = []
        for root in roots:
            if root.free_symbols or root.is_real is False:
                continue
            if sp.simplify(P_x * Q_y.subs(self.Y, root)) != 0:
                continue
            covered_constants = sp.solve(sp.Eq(generic_y, root), C)
            covered = any(
                not value.has(self.x) and sp.simplify(generic_y.subs(C, value) - root) == 0
                for value in covered_constants
            )
            if not covered:
                branches.append(sp.Eq(self.y, root, evaluate=False))
        return branches

    @staticmethod
    def _integrate_with_real_log(expression, variable):
        result = sp.integrate(expression, variable)
        if sp.simplify(expression - 1 / variable) == 0:
            return sp.log(sp.Abs(variable))
        return result

    @staticmethod
    def _step(number, title, expression, explanation, result, rule):
        return SolutionStep(
            number,
            title,
            str(expression),
            explanation,
            rule,
            operation=explanation,
            result=str(result),
            mathematical_rule=rule,
        )

    @staticmethod
    def _format_solution(solution):
        if isinstance(solution, sp.Or):
            branches = ", ".join(
                SeparableSolver._format_solution(branch)
                for branch in solution.args
            )
            return f"Or({branches})"
        if isinstance(solution, sp.Equality):
            return f"Eq({sp.sstr(solution.lhs)}, {sp.sstr(solution.rhs)})"
        return sp.sstr(solution)
