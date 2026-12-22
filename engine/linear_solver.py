import sympy as sp
from typing import List, Tuple

from engine.classifier import Classifier
from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep
from models.solver_results import FirstOrderResult


class FirstOrderLinearSolver:
    """Solves dy/dx + P(x)y = Q(x) with the integrating-factor method."""

    def __init__(self):
        self.parser = Parser()
        self.classifier = Classifier()
        self.verifier = Verifier()
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.dy_dx = sp.Symbol("dy/dx")
        self.last_general_solution = None
        self.last_particular_solution = None

    def solve_detailed(self, eq_str: str) -> FirstOrderResult:
        """Solve a first-order linear ODE and return both general and particular solutions."""
        steps, final_ans, success = self.solve(eq_str)
        try:
            eq, _, _ = self.parser.parse_equation(eq_str)
            classification = self.classifier.classify(eq)
            eq_type = classification.get("equation_type", "First-Order Linear ODE")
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
            method="Integrating Factor Method",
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
            eq, _, _ = self.parser.parse_equation(eq_str)
            conditions = self.parser.parse_initial_conditions(eq_str)
        except ValueError as exc:
            steps.append(SolutionStep(
                1, "Parsing Error", eq_str,
                f"Failed to parse differential equation: {exc}",
                "Invalid mathematical syntax or unsupported format.",
                "Parse the equation", "Parsing failed",
                "SymPy restricted parsing",
            ))
            return steps, f"Error: {exc}", False

        classification = self.classifier.classify(eq)
        if not classification["is_valid"] or not classification["is_linear"]:
            steps.append(SolutionStep(
                1, "Equation Classification", str(eq),
                "The equation is not in linear first-order form dy/dx + P(x)y = Q(x).",
                "Determine whether the integrating-factor method applies.",
                "Test linearity in y", "Not linear",
                "A linear equation has y and dy/dx only to the first power.",
            ))
            return steps, "Unsupported Equation Type (Not Linear)", False

        P_x = classification["P_x"]
        Q_x = classification["Q_x"]
        step_number = 1

        steps.append(SolutionStep(
            step_number, "Standard Linear Form", str(eq),
            "We identify the coefficient P(x) and the right-hand forcing function Q(x).",
            "Write the equation in standard linear form before applying the method.",
            "Rewrite as dy/dx + P(x)y = Q(x)",
            f"dy/dx + ({P_x})*y = {Q_x}",
            "Standard form of a first-order linear ODE",
        ))
        step_number += 1

        try:
            P_integral, integrating_factor = self.calculate_integrating_factor(
                P_x,
                self.x,
            )
        except Exception as exc:
            steps.append(SolutionStep(
                step_number, "Integrating Factor", "IF = exp(integral(P(x), x))",
                f"Could not calculate P(x)'s integral: {exc}",
                "Integrate P(x) to obtain the integrating factor.",
                "Integrate P(x)", "Integration failed",
                "IF = exp(integral(P(x), x))",
            ))
            return steps, "Integration Error", False

        steps.append(SolutionStep(
            step_number, "Calculate the Integrating Factor",
            "IF = exp(integral(P(x), x))",
            f"We integrate P(x) = {P_x} and exponentiate the result.",
            "Multiplying by IF makes the left side the derivative of y*IF.",
            f"integral({P_x}, x) = {P_integral}",
            f"IF = {integrating_factor}",
            "Integrating factor formula: IF = exp(integral(P(x), x))",
        ))
        step_number += 1

        left_product = sp.Mul(self.y, integrating_factor, evaluate=False)
        right_forcing = sp.simplify(Q_x * integrating_factor)

        steps.append(SolutionStep(
            step_number, "Multiply and Transform",
            f"IF*(dy/dx + ({P_x})*y) = IF*({Q_x})",
            f"Because IF' = IF*P(x), the left side becomes d/dx[y*IF].",
            "Use the product rule to combine the derivative terms.",
            f"d/dx[{left_product}] = {right_forcing}",
            f"d/dx[y*IF] = {right_forcing}",
            "Product rule and IF' = IF*P(x)",
        ))
        step_number += 1

        try:
            right_forcing, right_integral = self.integrate_linear_forcing(
                Q_x,
                integrating_factor,
                self.x,
            )
        except Exception as exc:
            steps.append(SolutionStep(
                step_number, "Integration", "Integral of Q(x)*IF",
                f"Could not integrate the right side: {exc}",
                "Integrate both sides with respect to x.",
                "Integrate Q(x)*IF", "Integration failed",
                "The fundamental theorem of calculus",
            ))
            return steps, "Integration Error", False

        C = sp.Symbol("C", real=True)
        steps.append(SolutionStep(
            step_number, "Integrate Both Sides",
            f"d/dx[y*IF] = {right_forcing}",
            f"We integrate Q(x)*IF = {right_forcing} and add C after the antiderivative.",
            "Integrate both sides and include one arbitrary constant.",
            f"y*IF = integral({right_forcing}, x) + C",
            f"y*{integrating_factor} = {right_integral} + C",
            "Integral of a derivative; integration constant",
        ))
        step_number += 1

        general_solution = sp.simplify((right_integral + C) / integrating_factor)
        general_equation = sp.Equality(self.y, general_solution)
        self.last_general_solution = str(general_equation)

        steps.append(SolutionStep(
            step_number, "Solve for y",
            f"y*IF = {right_integral} + C",
            f"We divide both sides by IF = {integrating_factor}.",
            "Isolate y to obtain the general explicit solution.",
            f"y = ({right_integral} + C)/({integrating_factor})",
            str(general_equation),
            "Algebraic division",
        ))
        step_number += 1

        if conditions:
            C_values = []
            for x0, y0 in conditions:
                equation = sp.Eq(general_solution.subs(self.x, x0), y0)
                C_values.extend(sp.solve(equation, C))
            if not C_values or C_values[0].has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                return steps, "Initial Condition Error: Could not solve for C from the given condition.", False
            C_value = sp.simplify(C_values[0])
            particular_solution = sp.simplify(general_solution.subs(C, C_value))
            particular_equation = sp.Equality(self.y, particular_solution)
            self.last_particular_solution = str(particular_equation)
            general_equation = particular_equation
            steps.append(SolutionStep(
                step_number, "Apply Initial Condition",
                f"y({conditions[0][0]}) = {conditions[0][1]}",
                "We substitute the initial value into the general solution and solve for C.",
                "Use the initial condition to determine the unique particular solution.",
                f"C = {C_value}",
                str(general_equation),
                "Initial-value problem substitution",
            ))

        return steps, str(general_equation), True

    @staticmethod
    def calculate_integrating_factor(P_x, variable):
        """Return the antiderivative of P and its integrating factor."""
        P_integral = sp.integrate(P_x, variable)
        return P_integral, sp.exp(P_integral)

    @staticmethod
    def integrate_linear_forcing(Q_x, integrating_factor, variable):
        """Return the integrating-factor forcing term and its antiderivative."""
        forcing = sp.simplify(Q_x * integrating_factor)
        return forcing, sp.integrate(forcing, variable)
