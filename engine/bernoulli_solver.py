import sympy as sp
from typing import List, Tuple

from engine.parser import Parser
from engine.classifier import Classifier
from models.solution_step import SolutionStep


class BernoulliSolver:
    """Solves dy/dx + P(x)y = Q(x)y**n using v = y**(1-n)."""

    def __init__(self):
        self.parser = Parser()
        self.classifier = Classifier()
        self.x = sp.Symbol("x", real=True)
        self.y = sp.Function("y")(self.x)
        self.dy_dx = sp.Symbol("dy/dx")

    def solve(self, eq_str: str) -> Tuple[List[SolutionStep], str, bool]:
        steps: List[SolutionStep] = []
        try:
            eq, _, _ = self.parser.parse_equation(eq_str)
        except ValueError as exc:
            steps.append(SolutionStep(
                1, "Parsing Error", eq_str,
                f"Failed to parse differential equation: {exc}",
                "Invalid mathematical syntax or unsupported format.",
                "Parse the equation", "Parsing failed",
                "SymPy restricted parsing",
            ))
            return steps, "Error: Invalid Input", False

        classification = self.classifier.classify(eq)
        if not classification["is_valid"] or not classification["is_bernoulli"]:
            steps.append(SolutionStep(
                1, "Equation Classification", str(eq),
                "The equation is not in Bernoulli form dy/dx + P(x)y = Q(x)y^n.",
                "Check for P(x), Q(x), and a nonlinear exponent n.",
                "Test Bernoulli structure", "Not Bernoulli",
                "Bernoulli form requires n != 0 and n != 1.",
            ))
            return steps, "Unsupported Equation Type (Not Bernoulli)", False

        P_x = classification["P_x"]
        Q_x = classification["Q_x"]
        n = classification["n"]
        step = 1

        steps.append(SolutionStep(
            step, "Identify Bernoulli Form", str(eq),
            f"We identify P(x) = {P_x}, Q(x) = {Q_x}, and n = {n}.",
            "Extract the coefficients and exponent from the standard Bernoulli form.",
            f"P(x)={P_x}, Q(x)={Q_x}, n={n}",
            f"dy/dx + ({P_x})y = ({Q_x})y**({n})",
            "Standard Bernoulli form",
        ))
        step += 1

        v = sp.Symbol("v", real=True)
        exponent = sp.simplify(1 - n)
        steps.append(SolutionStep(
            step, "Introduce the Substitution",
            f"v = y**({exponent})",
            f"We set v equal to y raised to 1-n = {exponent}.",
            "Remove the nonlinear y**n term after the equation is divided by y**n.",
            f"v = y**{exponent}",
            f"v = y**({exponent})",
            "Bernoulli substitution",
        ))
        step += 1

        dv_dx = sp.simplify(exponent * sp.Symbol("y", real=True)**(-n) * self.dy_dx)
        steps.append(SolutionStep(
            step, "Differentiate the Substitution",
            f"v = y**({exponent})",
            f"Using the chain rule gives dv/dx = {exponent} y**(-n) dy/dx.",
            "Convert derivatives of y into derivatives of v.",
            f"d/dx[y**({exponent})]",
            f"dv/dx = {exponent} y**(-n) dy/dx",
            "Chain rule",
        ))
        step += 1

        P_v = sp.simplify(exponent * P_x)
        Q_v = sp.simplify(exponent * Q_x)
        transformed = sp.Eq(
            sp.Symbol("dv/dx"),
            sp.simplify(Q_v - P_v * v),
        )
        steps.append(SolutionStep(
            step, "Transform into a Linear Equation",
            f"y**(-n)dy/dx + P(x)y**(1-n) = Q(x)",
            f"After multiplying by y**(-n), the substitution gives dv/dx + {P_v}v = {Q_v}.",
            "The nonlinear term becomes linear in v because v = y**(1-n).",
            f"dv/dx + ({P_v})v = {Q_v}",
            str(transformed),
            "Bernoulli substitution and division by y**n",
        ))
        step += 1

        try:
            P_integral = sp.integrate(P_v, self.x)
            integrating_factor = sp.exp(P_integral)
        except Exception as exc:
            steps.append(SolutionStep(
                step, "Integrating Factor",
                "IF = exp(integral(Pv(x), x))",
                f"Could not calculate the integrating factor: {exc}",
                "Integrate the coefficient of v.",
                "Integrate Pv(x)", "Integration failed",
                "IF = exp(integral(Pv(x), x))",
            ))
            return steps, "Integration Error", False

        right_forcing = sp.simplify(Q_v * integrating_factor)
        steps.append(SolutionStep(
            step, "Calculate the Integrating Factor",
            "IF = exp(integral(Pv(x), x))",
            f"Pv(x) = {P_v}, so the integrating factor is IF = {integrating_factor}.",
            "Use the integrating-factor formula for dv/dx + Pv(x)v = Qv(x).",
            f"Pv integral = {P_integral}",
            f"IF = {integrating_factor}",
            "Integrating factor formula",
        ))
        step += 1

        steps.append(SolutionStep(
            step, "Multiply the Linear Equation",
            f"IF*(dv/dx + ({P_v})v) = IF*({Q_v})",
            f"The product rule gives d/dx(v*IF) = {right_forcing}.",
            "Combine the transformed derivative terms.",
            f"d/dx(v*IF) = {right_forcing}",
            f"d/dx(v*IF) = {right_forcing}",
            "Product rule",
        ))
        step += 1

        try:
            right_integral = sp.integrate(right_forcing, self.x)
        except Exception as exc:
            steps.append(SolutionStep(
                step, "Integration",
                f"d/dx(v*IF) = {right_forcing}",
                f"Could not integrate the right side: {exc}",
                "Integrate both sides with respect to x.",
                "Integrate Qv(x)*IF", "Integration failed",
                "Fundamental theorem of calculus",
            ))
            return steps, "Integration Error", False

        C = sp.Symbol("C", real=True)
        v_solution = sp.simplify((right_integral + C) / integrating_factor)
        steps.append(SolutionStep(
            step, "Integrate and Solve for v",
            f"v*IF = integral({right_forcing}, x) + C",
            f"The integral is {right_integral}, so v = ({right_integral} + C)/({integrating_factor}).",
            "Integrate both sides and isolate v.",
            f"v*{integrating_factor} = {right_integral} + C",
            f"v = {v_solution}",
            "Integration and algebraic division",
        ))
        step += 1

        inverse_exponent = sp.Rational(1, 1) / exponent
        general_y = sp.simplify(v_solution**inverse_exponent)
        general_equation = sp.Equality(self.y, general_y)

        steps.append(SolutionStep(
            step, "Substitute Back",
            f"v = y**({exponent}), v = {v_solution}",
            f"Solving y**({exponent}) = v gives y = v**(1/{exponent}).",
            "Restore the original dependent variable.",
            f"y = [{v_solution}]**(1/({exponent}))",
            str(general_equation),
            "Back-substitution",
        ))
        step += 1

        conditions = self.parser.parse_initial_conditions(eq_str)
        if conditions:
            C_values = []
            for x0, y0 in conditions:
                equation = sp.Eq(general_y.subs(self.x, x0), y0)
                C_values.extend(sp.solve(equation, C))
            if C_values:
                C_value = C_values[0]
                particular_y = sp.simplify(general_y.subs(C, C_value))
                general_equation = sp.Equality(self.y, particular_y)
                steps.append(SolutionStep(
                    step, "Apply Initial Condition",
                    f"y({conditions[0][0]}) = {conditions[0][1]}",
                    "We substitute the initial value and solve for C.",
                    "Use the initial condition to determine the particular solution.",
                    f"C = {C_value}",
                    str(general_equation),
                    "Initial-value substitution",
                ))

        lost_zero = n.is_positive is True
        if lost_zero:
            steps.append(SolutionStep(
                step + 1, "Special Solution",
                "y = 0",
                f"Division by y**n is not valid at y=0; y=0 is an additional solution because n={n}>0.",
                "Check the solution that may be lost during division.",
                "Substitute y=0 into the original equation",
                "y=0 satisfies the equation",
                "Lost-solution analysis",
            ))

        return steps, str(general_equation), True
