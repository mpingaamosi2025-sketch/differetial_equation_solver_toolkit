import sympy as sp
from typing import List, Tuple

from engine.classifier import Classifier
from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep
from models.solver_results import FirstOrderResult


class SeparableSolver:
    """Solve first-order equations dy/dx = f(x)g(y), including one-variable cases and IVPs."""

    def __init__(self):
        self.parser = Parser()
        self.classifier = Classifier()
        self.verifier = Verifier()
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.Y = sp.Symbol("Y", real=True)
        self.last_general_solution = None
        self.last_particular_solution = None

    def solve_detailed(self, eq_str: str) -> FirstOrderResult:
        """Solve a separable ODE and return a structured result with general and particular solutions."""
        steps, final_ans, success = self.solve(eq_str)
        try:
            equation, _, _ = self.parser.parse_equation(eq_str)
            classification = self.classifier.classify(equation)
            eq_type = classification.get("equation_type", "First-Order Separable ODE")
            conditions = self.parser.parse_initial_conditions(eq_str)
        except ValueError:
            eq_type = "Unknown"
            conditions = []

        verified, verif_details = (False, final_ans)
        if success:
            verified, verif_details = self.verifier.verify_with_ic(eq_str, final_ans, conditions)

        return FirstOrderResult(
            success=success,
            equation_str=eq_str,
            equation_type=eq_type,
            method="Separation of Variables",
            general_solution=self.last_general_solution or (final_ans if success else ""),
            particular_solution=self.last_particular_solution,
            final_solution=final_ans if success else "",
            verified=verified,
            verification_details=verif_details,
            initial_conditions=conditions,
            steps=steps,
            error_message="" if success else final_ans,
        )

    def solve(self, eq_str: str) -> Tuple[List[SolutionStep], str, bool]:
        steps: List[SolutionStep] = []
        self.last_general_solution = None
        self.last_particular_solution = None
        try:
            equation, _, _ = self.parser.parse_equation(eq_str)
            conditions = self.parser.parse_initial_conditions(eq_str)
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
            return self._solve_zero(eq_str, equation, C, steps, conditions)

        if Q_y == 1 or not Q_y.has(self.Y):
            return self._solve_x_only(eq_str, equation, P_x, C, steps, conditions)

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

        general_solution_text = self._format_solution(general_solution)
        self.last_general_solution = general_solution_text
        solution_text = general_solution_text

        # Apply numeric initial condition y(x0) = y0 when supplied to find the particular solution.
        if conditions:
            particular_eq, c_val, ic_error = self._apply_initial_conditions(
                general_solution,
                generic_y,
                implicit,
                branches,
                conditions,
                C,
                y_symbol,
            )
            if ic_error:
                steps.append(self._step(
                    len(steps) + 1, "Initial Condition Error", str(conditions),
                    ic_error, "Could not apply initial condition",
                    "Initial-value substitution",
                ))
                return steps, f"Initial Condition Error: {ic_error}", False

            solution_text = self._format_solution(particular_eq)
            self.last_particular_solution = solution_text
            ic_label = ", ".join(f"y({x0}) = {y0}" for x0, y0 in conditions)
            c_summary = f"C = {c_val}" if c_val is not None else "Singular branch selected"
            steps.append(self._step(
                len(steps) + 1, "Apply Initial Condition",
                f"{ic_label} ({c_summary})",
                "Substitute the initial condition into the general solution to determine the particular solution.",
                solution_text,
                "Initial-value problem substitution",
            ))

        verified, details = self.verifier.verify_with_ic(eq_str, solution_text, conditions)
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

    def _solve_x_only(self, eq_str, equation, integrand, C, steps, conditions=None):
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
        self.last_general_solution = str(solution)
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

        active_y = general_y
        active_solution = solution
        if conditions:
            x0, y0 = conditions[0]
            try:
                c_sols = sp.solve(sp.Eq(general_y.subs(self.x, x0), y0), C)
            except (NotImplementedError, ValueError):
                c_sols = []
            if not c_sols or c_sols[0].has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                return steps, f"Initial Condition Error: Could not solve for C at y({x0}) = {y0}.", False
            c_val = sp.simplify(c_sols[0])
            active_y = sp.simplify(general_y.subs(C, c_val))
            active_solution = sp.Eq(self.y, active_y, evaluate=False)
            self.last_particular_solution = str(active_solution)
            steps.append(self._step(
                len(steps) + 1, "Apply Initial Condition",
                f"y({x0}) = {y0}",
                f"Substitute x = {x0}, y = {y0} into the general solution to obtain C = {c_val}.",
                str(active_solution),
                "Initial-value problem substitution",
            ))

        derivative_check = sp.Eq(
            sp.Derivative(active_y, self.x, evaluate=False),
            integrand,
            evaluate=False,
        )
        verified, details = self.verifier.verify_with_ic(eq_str, str(active_solution), conditions)
        verification_step = self._step(
            len(steps) + 1, "Verify the Solution", str(derivative_check),
            "Differentiate the proposed solution and compare it with the original right-hand side.",
            details,
            "Direct differentiation and substitution",
        )
        verification_step.rendered_expression = (
            r"\frac{d}{dx}\left["
            + sp.latex(active_y)
            + r"\right] = "
            + sp.latex(integrand)
        )
        steps.append(verification_step)
        if not verified:
            return steps, f"Unverified solution: {active_solution}. {details}", False
        return steps, str(active_solution), True

    def _solve_zero(self, eq_str, equation, C, steps, conditions=None):
        steps.append(self._step(
            2, "Recognize the Zero Right-Hand Side", "dy/dx = 0",
            "The derivative is zero, so y is constant on each solution interval.",
            "Integrate dy/dx = 0",
            "A function with zero derivative on an interval is constant",
        ))
        solution = sp.Eq(self.y, C, evaluate=False)
        self.last_general_solution = str(solution)
        steps.append(self._step(
            3, "Integrate and Present the General Solution",
            "integral(dy) = integral(0, x)",
            "Integrating gives an arbitrary constant.",
            str(solution),
            "Indefinite integration",
        ))
        active_solution = solution
        if conditions:
            x0, y0 = conditions[0]
            active_solution = sp.Eq(self.y, y0, evaluate=False)
            self.last_particular_solution = str(active_solution)
            steps.append(self._step(
                len(steps) + 1, "Apply Initial Condition",
                f"y({x0}) = {y0}",
                f"Since y is constant, y({x0}) = {y0} fixes C = {y0}.",
                str(active_solution),
                "Initial-value problem substitution",
            ))
        verified, details = self.verifier.verify_with_ic(eq_str, str(active_solution), conditions)
        steps.append(self._step(
            len(steps) + 1, "Verify by Differentiation", str(active_solution),
            "Differentiate the constant solution and substitute it into the equation.",
            details,
            "Direct differentiation and substitution",
        ))
        if not verified:
            return steps, f"Unverified solution: {active_solution}. {details}", False
        return steps, str(active_solution), True

    def _apply_initial_conditions(
        self, general_solution, generic_y, implicit, branches, conditions, C, y_symbol
    ):
        """Determine C (or a singular branch) from numeric initial conditions y(x0)=y0."""
        x0, y0 = conditions[0]

        # Check singular constant branches first (e.g., y = 0 lost during division).
        for branch in branches[1:]:
            if isinstance(branch, sp.Equality) and branch.lhs == self.y:
                if sp.simplify(branch.rhs - y0) == 0:
                    return branch, None, None

        # Try explicit general branch if available.
        if generic_y is not None:
            try:
                c_values = sp.solve(sp.Eq(generic_y.subs(self.x, x0), y0), C)
            except (NotImplementedError, ValueError):
                c_values = []
            for candidate in c_values:
                if candidate.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                    continue
                c_val = sp.simplify(candidate)
                part_y = sp.simplify(generic_y.subs(C, c_val))
                if all(
                    sp.simplify(part_y.subs(self.x, xi) - yi) == 0
                    for xi, yi in conditions
                ):
                    return sp.Eq(self.y, part_y, evaluate=False), c_val, None

        # Fall back to substituting into the implicit integrated relation.
        try:
            imp_eval = sp.Eq(
                implicit.lhs.subs({y_symbol: y0, self.x: x0}),
                implicit.rhs.subs({y_symbol: y0, self.x: x0}),
            )
            c_values = sp.solve(imp_eval, C)
        except (NotImplementedError, ValueError):
            c_values = []
        if not c_values:
            return None, None, f"Could not determine integration constant C for y({x0}) = {y0}."
        c_val = sp.simplify(c_values[0])
        part_implicit = sp.Eq(
            implicit.lhs.subs(y_symbol, self.y),
            sp.simplify(implicit.rhs.subs(C, c_val)),
            evaluate=False,
        )
        # Attempt to isolate y(x) cleanly for the particular implicit relation.
        try:
            solved_part = sp.solve(part_implicit, self.y)
            for candidate_y in solved_part:
                if sp.simplify(candidate_y.subs(self.x, x0) - y0) == 0:
                    return sp.Eq(self.y, sp.simplify(candidate_y), evaluate=False), c_val, None
        except (NotImplementedError, ValueError):
            pass
        return part_implicit, c_val, None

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
