import sympy as sp
from typing import List, Tuple

from engine.classifier import Classifier
from engine.linear_solver import FirstOrderLinearSolver
from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep
from models.solver_results import FirstOrderResult


class BernoulliSolver:
    """Solve y' + P(x)y = Q(x)y**n by transforming it to a linear ODE."""

    def __init__(self):
        self.parser = Parser()
        self.classifier = Classifier()
        self.linear_solver = FirstOrderLinearSolver()
        self.verifier = Verifier()
        self.x = self.parser.x
        self.y = self.parser.y
        self.dy_dx = sp.Symbol("dy/dx")
        self.last_general_solution = None
        self.last_particular_solution = None

    def solve_detailed(self, eq_str: str) -> FirstOrderResult:
        """Solve a Bernoulli ODE and return both general and particular solutions."""
        steps, final_ans, success = self.solve(eq_str)
        try:
            eq, _, _ = self.parser.parse_equation(eq_str)
            classification = self.classifier.classify(eq)
            eq_type = classification.get("equation_type", "First-Order Bernoulli ODE")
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
            method="Bernoulli Substitution",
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
        self.last_general_solution = None
        self.last_particular_solution = None
        try:
            equation, _, _ = self.parser.parse_equation(eq_str)
        except ValueError as exc:
            return self._failure(
                eq_str,
                "Parsing Error",
                f"Failed to parse differential equation: {exc}",
                f"Error: {exc}",
            )

        classification = self.classifier.classify(equation)
        if not classification["is_valid"]:
            return self._failure(
                str(equation),
                "Equation Classification",
                classification.get("details", "Invalid differential equation."),
                "Unsupported Equation Type",
            )

        if not classification["is_bernoulli"]:
            if classification["is_linear"]:
                return self._solve_linear_special_case(eq_str, equation)
            return self._failure(
                str(equation),
                "Equation Classification",
                "The equation is not in Bernoulli form "
                "dy/dx + P(x)y = Q(x)y**n with constant n != 0, 1.",
                "Unsupported Equation Type (Not Bernoulli)",
            )

        P_x = classification["bernoulli_P_x"]
        Q_x = classification["bernoulli_Q_x"]
        n = classification["bernoulli_n"]
        if n.is_real is not True or n.is_finite is False:
            return self._failure(
                str(equation),
                "Unsupported Bernoulli Exponent",
                "The Bernoulli exponent must be a finite real constant.",
                "Unsupported Bernoulli exponent",
            )

        exponent = sp.simplify(1 - n)
        if sp.simplify(exponent) == 0:
            return self._solve_linear_special_case(eq_str, equation)

        v = sp.Function("v")(self.x)
        C = sp.Symbol("C", real=True)
        y = self.y
        y_prime = sp.Derivative(y, self.x, evaluate=False)
        v_prime = sp.Derivative(v, self.x, evaluate=False)
        y_symbol = sp.Symbol("y", real=True)

        original_form = sp.Eq(
            y_prime + P_x * y,
            Q_x * y**n,
            evaluate=False,
        )
        steps = [
            self._step(
                1,
                "Identify the Bernoulli Equation",
                str(equation),
                "The equation has the Bernoulli form y' + P(x)y = Q(x)y^n.",
                str(original_form),
                "Recognize the first-order Bernoulli form",
                sp.latex(original_form),
            ),
            self._step(
                2,
                "Identify P(x), Q(x), and n",
                f"P(x) = {P_x}, Q(x) = {Q_x}, n = {n}",
                "Read the coefficient of y, the forcing function, and the constant exponent from the standard form.",
                f"P(x) = {P_x}, Q(x) = {Q_x}, n = {n}",
                "Coefficient and exponent identification",
                sp.latex(sp.Tuple(P_x, Q_x, n)),
            ),
        ]

        substitution = sp.Eq(
            sp.Symbol("v", real=True),
            y_symbol**exponent,
            evaluate=False,
        )
        steps.append(self._step(
            3,
            "Introduce the Substitution",
            f"v = y**({exponent})",
            f"Set v = y^(1-n) = y^({exponent}) to remove the nonlinear power of y.",
            str(substitution),
            "Bernoulli substitution",
            sp.latex(substitution),
        ))

        chain_rule = sp.Eq(
            v_prime,
            exponent * y**(-n) * y_prime,
            evaluate=False,
        )
        steps.append(self._step(
            4,
            "Differentiate the Substitution",
            f"v = y**({exponent})",
            "Apply the chain rule to v = y^(1-n).",
            str(chain_rule),
            "Chain rule",
            sp.latex(chain_rule),
        ))

        divided_form = sp.Eq(
            y_prime * y**(-n) + P_x * y**exponent,
            Q_x,
            evaluate=False,
        )
        domain_note = (
            "This division is performed only where y != 0; any valid zero solution "
            "is checked separately."
        )
        steps.append(self._step(
            5,
            "Divide by y^n",
            str(divided_form),
            f"Divide the original equation by y^n. {domain_note}",
            str(divided_form),
            "Division by y^n on intervals where y is nonzero",
            sp.latex(divided_form),
        ))

        P_v = sp.simplify(exponent * P_x)
        Q_v = sp.simplify(exponent * Q_x)
        transformed = sp.Eq(
            v_prime + P_v * v,
            Q_v,
            evaluate=False,
        )
        steps.append(self._step(
            6,
            "Obtain the First-Order Linear Equation",
            str(transformed),
            "Use dv/dx = (1-n)y^(-n)dy/dx and v = y^(1-n); the result is linear in v.",
            str(transformed),
            "Bernoulli substitution",
            sp.latex(transformed),
        ))

        try:
            P_integral, integrating_factor = (
                self.linear_solver.calculate_integrating_factor(
                    P_v,
                    self.x,
                )
            )
        except Exception as exc:
            return self._integration_failure(
                steps, "Integrating Factor", exc
            )
        if P_integral.has(sp.Integral):
            return self._integration_failure(
                steps,
                "Integrating Factor",
                "SymPy could not evaluate the integral of (1-n)P(x).",
            )

        integrating_factor = sp.simplify(integrating_factor)
        if integrating_factor.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            return self._integration_failure(
                steps, "Integrating Factor", "The integrating factor is undefined."
            )
        integrating_factor_step = sp.Eq(
            sp.Symbol("mu", positive=True),
            sp.exp(sp.Integral(P_v, self.x)),
            evaluate=False,
        )
        steps.append(self._step(
            7,
            "Calculate the Integrating Factor",
            f"mu = exp(integral({P_v}, x))",
            f"Integrate (1-n)P(x) = {P_v}; the integrating factor is exp({P_integral}).",
            f"mu = {integrating_factor}",
            "Integrating factor mu = exp(integral((1-n)P(x), x))",
            sp.latex(integrating_factor_step),
        ))

        right_forcing = sp.simplify(Q_v * integrating_factor)
        product_derivative = sp.Eq(
            sp.Derivative(integrating_factor * v, self.x, evaluate=False),
            right_forcing,
            evaluate=False,
        )
        steps.append(self._step(
            8,
            "Multiply by the Integrating Factor",
            str(product_derivative),
            "Multiplication by mu turns the left side into d(mu*v)/dx by the product rule.",
            str(product_derivative),
            "Product rule and mu' = P_v*mu",
            sp.latex(product_derivative),
        ))

        try:
            right_forcing, right_integral = (
                self.linear_solver.integrate_linear_forcing(
                    Q_v,
                    integrating_factor,
                    self.x,
                )
            )
        except Exception as exc:
            return self._integration_failure(steps, "Integration", exc)
        if right_integral.has(sp.Integral):
            return self._integration_failure(
                steps,
                "Integration",
                "SymPy could not evaluate the transformed right-hand integral.",
            )

        integrated_equation = sp.Eq(
            sp.Integral(
                sp.Derivative(integrating_factor * v, self.x, evaluate=False),
                self.x,
            ),
            sp.Integral(right_forcing, self.x),
            evaluate=False,
        )
        integrated_result = sp.Eq(
            integrating_factor * v,
            right_integral + C,
            evaluate=False,
        )
        steps.append(self._step(
            9,
            "Integrate Both Sides",
            str(integrated_equation),
            "Integrate the product derivative and the transformed forcing function; include one constant of integration.",
            str(integrated_result),
            "Indefinite integration",
            sp.latex(integrated_equation),
        ))

        v_solution = sp.simplify((right_integral + C) / integrating_factor)
        v_solution_equation = sp.Eq(v, v_solution, evaluate=False)
        steps.append(self._step(
            10,
            "Solve for the Substituted Variable",
            str(v_solution_equation),
            "Divide by the nonzero integrating factor to isolate v.",
            str(v_solution_equation),
            "Algebraic isolation of v",
            sp.latex(v_solution_equation),
        ))

        try:
            general_y = sp.simplify(v_solution ** (sp.Integer(1) / exponent))
        except (ValueError, TypeError, NotImplementedError) as exc:
            return self._failure_from_steps(
                steps,
                "Back-Substitution Error",
                f"Could not express y from v = y^(1-n): {exc}",
                f"Back-substitution Error: {exc}",
            )
        general_solution = sp.Eq(y, general_y, evaluate=False)
        # Preserve the full general solution (including y=0 branch for n > 0) before applying ICs.
        full_general_branches = [general_solution]
        if n.is_positive is True:
            full_general_branches.append(sp.Eq(y, 0, evaluate=False))
        self.last_general_solution = self._format_solution(
            sp.Or(*full_general_branches, evaluate=False)
            if len(full_general_branches) > 1
            else general_solution
        )

        try:
            conditions = self.parser.parse_initial_conditions(eq_str)
        except ValueError as exc:
            return self._failure_from_steps(
                steps,
                "Initial Condition Error",
                str(exc),
                f"Initial Condition Error: {exc}",
            )

        if conditions:
            steps.append(self._step(
                11,
                "Substitute Back",
                self._format_solution(general_solution),
                f"Recover y from v using y = v^(1/(1-n)) = v^({sp.sstr(1 / exponent)}).",
                self._format_solution(general_solution),
                "Back-substitution",
                sp.latex(general_solution),
            ))
            particular_solution, constant, error = self._apply_initial_conditions(
                general_y,
                conditions,
                C,
            )
            if error:
                return self._failure_from_steps(
                    steps,
                    "Initial Condition Error",
                    error,
                    f"Initial Condition Error: {error}",
                )
            general_solution = particular_solution
            self.last_particular_solution = self._format_solution(particular_solution)
            if constant is not None:
                steps.append(self._step(
                    12,
                    "Apply Initial Condition",
                    f"C = {constant}",
                    "Substitute the initial value into the transformed general solution and solve for C.",
                    str(general_solution),
                    "Initial-value substitution",
                    sp.latex(general_solution),
                ))
            else:
                steps.append(self._step(
                    12,
                    "Apply the Zero Initial Condition",
                    "y(x) = 0",
                    "The initial value y(a)=0 selects the zero solution, which was excluded when dividing by y^n.",
                    str(general_solution),
                    "Check the solution lost by division",
                    sp.latex(general_solution),
                ))
        else:
            solution_branches = [general_solution]
            if n.is_positive is True:
                zero_solution = sp.Eq(y, 0, evaluate=False)
                solution_branches.append(zero_solution)
            general_solution = sp.Or(*solution_branches, evaluate=False)

            domain_explanation = (
                "The explicit branch is valid on real intervals where its powers "
                "are defined and the substitution is reversible."
            )
            if n.is_positive is True:
                domain_explanation += (
                    " The additional solution y=0 is retained because division "
                    "by y^n excluded it."
                )
            if not sp.sympify(n).is_integer:
                domain_explanation += (
                    " For a non-integer exponent, restrict to intervals satisfying "
                    "the real-power domain; verification reports any such condition."
                )
            steps.append(self._step(
                11,
                "Substitute Back",
                self._format_solution(general_solution),
                f"Use y = v^(1/(1-n)) = v^({sp.sstr(1 / exponent)}). {domain_explanation}",
                self._format_solution(general_solution),
                "Back-substitution and real-domain branch check",
                sp.latex(general_solution),
            ))

        solution_text = self._format_solution(general_solution)
        verified, verification_details = self.verifier.verify_with_ic(
            eq_str, solution_text, conditions
        )
        if not verified:
            return self._failure_from_steps(
                steps,
                "Verification Failed",
                verification_details,
                f"Unverified solution: {solution_text}. {verification_details}",
            )

        verification_y = (
            general_solution.rhs
            if isinstance(general_solution, sp.Equality)
            else general_y
        )
        verification_equation = sp.Eq(
            sp.diff(verification_y, self.x) + P_x * verification_y,
            Q_x * verification_y**n,
            evaluate=False,
        )
        steps.append(self._step(
            len(steps) + 1,
            "Verify the Final Solution",
            str(verification_equation),
            f"Substitution into the original equation: {verification_details}",
            solution_text,
            "Differentiate and substitute into the original Bernoulli equation",
            sp.latex(verification_equation),
        ))
        return steps, solution_text, True

    def _solve_linear_special_case(self, eq_str, equation):
        steps, solution, success = self.linear_solver.solve(eq_str)
        self.last_general_solution = self.linear_solver.last_general_solution
        self.last_particular_solution = self.linear_solver.last_particular_solution
        prefix = self._step(
            1,
            "Reduce to a Linear Equation",
            str(equation),
            "The nonlinear coefficient vanishes for n=0 or n=1, so the equation is handled by the existing first-order linear method.",
            "Use the first-order linear solver.",
            "Bernoulli special case n=0 or n=1",
            sp.latex(equation),
        )
        if not success:
            return [prefix] + steps, solution, False

        for index, step in enumerate(steps, start=2):
            step.step_number = index
        verified, details = self.verifier.verify(eq_str, solution)
        steps = [prefix] + steps
        steps.append(self._step(
            len(steps) + 1,
            "Verify the Linear Special Case",
            solution,
            f"Check the reduced solution against the original equation: {details}",
            solution,
            "Substitute the differentiated solution into the original equation",
            self._latex_or_fallback(solution),
        ))
        if not verified:
            return steps, f"Unverified solution: {solution}. {details}", False
        return steps, solution, True

    def _apply_initial_conditions(self, general_y, conditions, constant):
        if any(y_value == 0 for _, y_value in conditions):
            if not all(y_value == 0 for _, y_value in conditions):
                return (
                    None,
                    None,
                    "Initial conditions spanning zero and nonzero values may require "
                    "a piecewise solution, which this solver does not represent.",
                )
            return sp.Eq(self.y, 0, evaluate=False), None, None

        constant_values = []
        for x_value, y_value in conditions:
            equation = sp.Eq(general_y.subs(self.x, x_value), y_value)
            try:
                constant_values.extend(sp.solve(equation, constant))
            except (NotImplementedError, ValueError):
                return None, None, "Could not determine the integration constant."
        if not constant_values:
            return None, None, "Could not determine the integration constant."

        selected = sp.simplify(constant_values[0])
        particular_y = sp.simplify(general_y.subs(constant, selected))
        if any(
            sp.simplify(particular_y.subs(self.x, x_value) - y_value) != 0
            for x_value, y_value in conditions
        ):
            return None, None, "The supplied initial conditions are inconsistent."
        return sp.Eq(self.y, particular_y, evaluate=False), selected, None

    def _integration_failure(self, steps, title, error):
        details = f"Could not complete the required symbolic integration: {error}"
        steps.append(self._step(
            len(steps) + 1,
            title,
            "Symbolic integration",
            details,
            "Integration failed",
            "Symbolic integration",
            None,
        ))
        return steps, f"Integration Error: {error}", False

    def _failure(self, expression, title, explanation, answer):
        return [
            self._step(
                1,
                title,
                expression,
                explanation,
                answer,
                "Equation validation",
                None,
            )
        ], answer, False

    def _failure_from_steps(self, steps, title, explanation, answer):
        steps.append(self._step(
            len(steps) + 1,
            title,
            "Solution could not be completed",
            explanation,
            answer,
            "Validation",
            None,
        ))
        return steps, answer, False

    @staticmethod
    def _latex_or_fallback(expression):
        try:
            return sp.latex(sp.sympify(expression, evaluate=False))
        except (TypeError, ValueError, sp.SympifyError):
            return None

    @classmethod
    def _format_solution(cls, solution):
        if isinstance(solution, sp.Or):
            return "Or(" + ", ".join(
                cls._format_solution(branch) for branch in solution.args
            ) + ")"
        if isinstance(solution, sp.Equality):
            return (
                f"Eq({sp.sstr(solution.lhs)}, "
                f"{sp.sstr(solution.rhs)})"
            )
        return sp.sstr(solution)

    @staticmethod
    def _step(number, title, expression, explanation, result, rule, latex):
        return SolutionStep(
            step_number=number,
            title=title,
            expression=str(expression),
            explanation=explanation,
            reason=rule,
            operation=explanation,
            result=str(result),
            mathematical_rule=rule,
            rendered_expression=latex,
        )
