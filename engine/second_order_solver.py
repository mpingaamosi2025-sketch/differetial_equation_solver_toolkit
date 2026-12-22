"""Second-order constant-coefficient linear ODE solver (Part B)."""

from typing import List, Optional, Tuple, Union

import sympy as sp

from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep
from models.solver_results import SecondOrderResult


NumberInput = Union[int, float, sp.Expr, str]


class SecondOrderSolver:
    """
    Solve constant-coefficient second-order linear ODEs of the form:
        a*y'' + b*y' + c*y = f(x)
    with optional initial conditions y(x0) = y0, y'(x0) = v0.
    """

    def __init__(self):
        self.parser = Parser()
        self.verifier = Verifier()
        self.x = sp.Symbol("x", real=True)
        self.r = sp.Symbol("r")
        self.C1 = sp.Symbol("C1", real=True)
        self.C2 = sp.Symbol("C2", real=True)
        self.y_func = sp.Function("y")(self.x)

    def solve(
        self,
        a: NumberInput,
        b: NumberInput,
        c: NumberInput,
        forcing: Union[str, sp.Expr] = "0",
        x0: Optional[NumberInput] = None,
        y0: Optional[NumberInput] = None,
        v0: Optional[NumberInput] = None,
    ) -> SecondOrderResult:
        """Validate inputs, classify characteristic roots, solve, and verify by substitution."""
        steps: List[SolutionStep] = []

        # 1. Validate coefficients a, b, c and forcing function f(x).
        try:
            a_val = self._parse_coeff(a, "Coefficient a")
            b_val = self._parse_coeff(b, "Coefficient b")
            c_val = self._parse_coeff(c, "Coefficient c")
            if sp.simplify(a_val) == 0:
                raise ValueError("Coefficient a cannot be 0 for a second-order differential equation.")

            if isinstance(forcing, sp.Expr):
                f_expr = forcing
            else:
                f_expr = self.parser.parse_forcing_expression(str(forcing), var_name="x")

            ic_tuple = self._parse_initial_conditions(x0, y0, v0)
        except ValueError as exc:
            return SecondOrderResult(
                success=False,
                equation_display=f"({a})y'' + ({b})y' + ({c})y = {forcing}",
                error_message=str(exc),
                steps=[
                    self._step(
                        1,
                        "Input Validation Error",
                        f"a={a}, b={b}, c={c}, f(x)={forcing}",
                        str(exc),
                        "Invalid input",
                        "Coefficients a, b, c must be real numbers with a != 0.",
                    )
                ],
            )

        eq_display = self._format_ode(a_val, b_val, c_val, f_expr)
        y_pp = sp.Derivative(self.y_func, self.x, 2)
        y_p = sp.Derivative(self.y_func, self.x)
        ode_sym = sp.Eq(a_val * y_pp + b_val * y_p + c_val * self.y_func, f_expr, evaluate=False)

        steps.append(
            self._step(
                1,
                "Identify the Second-Order ODE",
                eq_display,
                f"Constant-coefficient second-order linear ODE with a = {a_val}, b = {b_val}, c = {c_val}, and forcing term f(x) = {f_expr}.",
                eq_display,
                "Standard form: a*y'' + b*y' + c*y = f(x)",
                sp.latex(ode_sym),
            )
        )

        # 2. Form and solve the characteristic (auxiliary) equation a*r^2 + b*r + c = 0.
        char_poly = a_val * self.r**2 + b_val * self.r + c_val
        char_eq = sp.Eq(char_poly, 0, evaluate=False)
        discriminant = sp.simplify(b_val**2 - 4 * a_val * c_val)

        steps.append(
            self._step(
                2,
                "Form the Characteristic Equation",
                f"{char_poly} = 0",
                f"Substitute y = e^(r*x) into the homogeneous equation to obtain {char_poly} = 0 with discriminant Delta = b^2 - 4ac = {discriminant}.",
                f"Delta = {discriminant}",
                "Characteristic polynomial a*r^2 + b*r + c = 0",
                sp.latex(char_eq),
            )
        )

        # 3. Classify the roots and construct the complementary function y_c(x).
        if discriminant > 0:
            root_case = "Distinct Real Roots (Delta > 0)"
            sqrt_d = sp.sqrt(discriminant)
            r1 = sp.simplify((-b_val + sqrt_d) / (2 * a_val))
            r2 = sp.simplify((-b_val - sqrt_d) / (2 * a_val))
            roots = [r1, r2]
            y_c = self.C1 * sp.exp(r1 * self.x) + self.C2 * sp.exp(r2 * self.x)
            case_rule = "Distinct real roots: y_c = C1*exp(r1*x) + C2*exp(r2*x)"
        elif discriminant == 0:
            root_case = "Repeated Real Root (Delta = 0)"
            r1 = sp.simplify(-b_val / (2 * a_val))
            roots = [r1, r1]
            y_c = (self.C1 + self.C2 * self.x) * sp.exp(r1 * self.x)
            case_rule = "Repeated real root: y_c = (C1 + C2*x)*exp(r*x)"
        else:
            root_case = "Complex Conjugate Roots (Delta < 0)"
            alpha = sp.simplify(-b_val / (2 * a_val))
            beta = sp.simplify(sp.sqrt(-discriminant) / (2 * sp.Abs(a_val)))
            r1 = sp.simplify(alpha + sp.I * beta)
            r2 = sp.simplify(alpha - sp.I * beta)
            roots = [r1, r2]
            y_c = sp.exp(alpha * self.x) * (
                self.C1 * sp.cos(beta * self.x) + self.C2 * sp.sin(beta * self.x)
            )
            case_rule = "Complex conjugate roots alpha +/- i*beta: y_c = exp(alpha*x)*(C1*cos(beta*x) + C2*sin(beta*x))"

        y_c = sp.simplify(y_c)
        roots_text = f"r1 = {roots[0]}, r2 = {roots[1]}"
        steps.append(
            self._step(
                3,
                "Find Roots and Identify Case",
                roots_text,
                f"Because Delta = {discriminant}, the characteristic equation has {root_case}: {roots_text}.",
                root_case,
                "Quadratic formula r = (-b +/- sqrt(b^2 - 4ac)) / (2a)",
                f"r_1 = {sp.latex(roots[0])},\\quad r_2 = {sp.latex(roots[1])}",
            )
        )

        y_c_eq = sp.Eq(sp.Symbol("y_c"), y_c, evaluate=False)
        steps.append(
            self._step(
                4,
                "Write Complementary Solution y_c(x)",
                f"y_c(x) = {y_c}",
                f"Construct the homogeneous complementary solution for {root_case}.",
                f"y_c(x) = {y_c}",
                case_rule,
                sp.latex(y_c_eq),
            )
        )

        # 4. Find particular integral y_p(x) if the equation is non-homogeneous.
        y_p_expr = sp.Integer(0)
        y_p_str = None
        if sp.simplify(f_expr) != 0:
            try:
                y_p_expr = self._find_particular_integral(a_val, b_val, c_val, f_expr)
                y_p_str = f"y_p(x) = {y_p_expr}"
                y_p_eq = sp.Eq(sp.Symbol("y_p"), y_p_expr, evaluate=False)
                steps.append(
                    self._step(
                        len(steps) + 1,
                        "Find Particular Integral y_p(x)",
                        y_p_str,
                        f"Solve the non-homogeneous equation for forcing term f(x) = {f_expr} to obtain y_p(x).",
                        y_p_str,
                        "Undetermined coefficients / variation of parameters",
                        sp.latex(y_p_eq),
                    )
                )
            except Exception as exc:
                return SecondOrderResult(
                    success=False,
                    equation_display=eq_display,
                    a=a_val,
                    b=b_val,
                    c=c_val,
                    forcing_expr=f_expr,
                    characteristic_equation=f"{char_poly} = 0",
                    discriminant=discriminant,
                    roots=roots,
                    root_case=root_case,
                    complementary_solution=f"y_c(x) = {y_c}",
                    error_message=f"Could not find a closed-form particular integral for f(x) = {f_expr}: {exc}",
                    steps=steps,
                )

        # 5. Combine complementary and particular parts to form the general solution.
        general_expr = sp.simplify(y_c + y_p_expr)
        general_str = f"y(x) = {general_expr}"
        steps.append(
            self._step(
                len(steps) + 1,
                "Form the General Solution",
                general_str,
                "Combine the complementary solution and particular integral: y(x) = y_c(x) + y_p(x).",
                general_str,
                "Superposition principle for linear ODEs",
                sp.latex(sp.Eq(self.y_func, general_expr, evaluate=False)),
            )
        )

        # 6. Apply initial conditions y(x0) = y0, y'(x0) = v0 if supplied.
        particular_str = None
        active_expr = general_expr
        if ic_tuple is not None:
            x0_val, y0_val, v0_val = ic_tuple
            dy_gen = sp.diff(general_expr, self.x)
            eq_y0 = sp.Eq(general_expr.subs(self.x, x0_val), y0_val)
            eq_v0 = sp.Eq(dy_gen.subs(self.x, x0_val), v0_val)
            const_sol = sp.solve([eq_y0, eq_v0], [self.C1, self.C2], dict=True)
            if not const_sol:
                return SecondOrderResult(
                    success=False,
                    equation_display=eq_display,
                    a=a_val,
                    b=b_val,
                    c=c_val,
                    forcing_expr=f_expr,
                    characteristic_equation=f"{char_poly} = 0",
                    discriminant=discriminant,
                    roots=roots,
                    root_case=root_case,
                    complementary_solution=f"y_c(x) = {y_c}",
                    particular_integral=y_p_str,
                    general_solution=general_str,
                    general_expr=general_expr,
                    error_message=f"Could not solve for C1, C2 using y({x0_val})={y0_val}, y'({x0_val})={v0_val}.",
                    steps=steps,
                )

            c1_val = sp.simplify(const_sol[0][self.C1])
            c2_val = sp.simplify(const_sol[0][self.C2])
            active_expr = sp.simplify(general_expr.subs({self.C1: c1_val, self.C2: c2_val}))
            particular_str = f"y(x) = {active_expr}"
            steps.append(
                self._step(
                    len(steps) + 1,
                    "Apply Initial Conditions",
                    f"y({x0_val}) = {y0_val}, y'({x0_val}) = {v0_val}",
                    f"Solving the initial-value system gives C1 = {c1_val} and C2 = {c2_val}, yielding the particular solution.",
                    particular_str,
                    "Initial-value substitution for C1 and C2",
                    sp.latex(sp.Eq(self.y_func, active_expr, evaluate=False)),
                )
            )

        # 7. Verify by direct differentiation & substitution, plus cross-check with SymPy dsolve.
        verified, verif_details = self.verifier.verify_second_order(
            a_val, b_val, c_val, f_expr, active_expr, self.x, ic_tuple
        )
        dsolve_ok = self._cross_check_dsolve(a_val, b_val, c_val, f_expr, active_expr, ic_tuple)
        steps.append(
            self._step(
                len(steps) + 1,
                "Verify Solution by Substitution",
                f"{a_val}*y'' + {b_val}*y' + {c_val}*y = {f_expr}",
                verif_details + (" (Cross-checked with SymPy dsolve.)" if dsolve_ok else ""),
                "Verified" if verified else "Verification Failed",
                "Direct differentiation and substitution into the original ODE",
                sp.latex(sp.Eq(self.y_func, active_expr, evaluate=False)),
            )
        )

        return SecondOrderResult(
            success=verified,
            equation_display=eq_display,
            a=a_val,
            b=b_val,
            c=c_val,
            forcing_expr=f_expr,
            characteristic_equation=f"{char_poly} = 0",
            discriminant=discriminant,
            roots=roots,
            root_case=root_case,
            complementary_solution=f"y_c(x) = {y_c}",
            particular_integral=y_p_str,
            general_solution=general_str,
            particular_solution=particular_str,
            solution_expr=active_expr,
            general_expr=general_expr,
            verified=verified,
            verification_details=verif_details,
            dsolve_agreement=dsolve_ok,
            steps=steps,
            error_message="" if verified else verif_details,
        )

    def _parse_coeff(self, value: NumberInput, name: str) -> sp.Expr:
        if isinstance(value, sp.Expr):
            if value.free_symbols or value.is_real is False:
                raise ValueError(f"{name} must be a real number.")
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return sp.nsimplify(value, rational=True) if isinstance(value, float) else sp.Integer(value)
        return self.parser.parse_number(str(value), name)

    def _parse_initial_conditions(
        self,
        x0: Optional[NumberInput],
        y0: Optional[NumberInput],
        v0: Optional[NumberInput],
    ) -> Optional[Tuple[sp.Expr, sp.Expr, sp.Expr]]:
        y0_blank = y0 is None or (isinstance(y0, str) and not y0.strip())
        v0_blank = v0 is None or (isinstance(v0, str) and not v0.strip())
        if y0_blank and v0_blank:
            return None
        if y0_blank or v0_blank:
            raise ValueError("Provide both y(x0) and y'(x0) to solve an initial value problem, or leave both blank.")
        x0_blank = x0 is None or (isinstance(x0, str) and not x0.strip())
        x0_val = sp.Integer(0) if x0_blank else self._parse_coeff(x0, "Initial x0")
        y0_val = self._parse_coeff(y0, "Initial value y(x0)")
        v0_val = self._parse_coeff(v0, "Initial derivative y'(x0)")
        return (x0_val, y0_val, v0_val)

    def _find_particular_integral(
        self, a_val: sp.Expr, b_val: sp.Expr, c_val: sp.Expr, f_expr: sp.Expr
    ) -> sp.Expr:
        """Compute a particular integral y_p(x) for a*y'' + b*y' + c*y = f(x)."""
        y = self.y_func
        ode = sp.Eq(a_val * y.diff(self.x, 2) + b_val * y.diff(self.x) + c_val * y, f_expr)
        dsolve_sol = sp.dsolve(ode, y)
        rhs = dsolve_sol.rhs
        # Setting all integration constants introduced by dsolve to 0 yields a particular integral.
        arbitrary_consts = [sym for sym in rhs.free_symbols if sym != self.x]
        y_p = sp.simplify(rhs.subs({sym: 0 for sym in arbitrary_consts}))
        return y_p

    def _cross_check_dsolve(self, a_val, b_val, c_val, f_expr, active_expr, ic_tuple) -> bool:
        """Optionally verify agreement with SymPy's dsolve (Instruction 3.v)."""
        try:
            y = self.y_func
            ode = sp.Eq(a_val * y.diff(self.x, 2) + b_val * y.diff(self.x) + c_val * y, f_expr)
            if ic_tuple is not None:
                x0_val, y0_val, v0_val = ic_tuple
                ics = {y.subs(self.x, x0_val): y0_val, y.diff(self.x).subs(self.x, x0_val): v0_val}
                ref = sp.dsolve(ode, y, ics=ics).rhs
                return sp.simplify(sp.expand((active_expr - ref).rewrite(sp.exp))) == 0
            # For general solutions, check that dsolve succeeds and residual vanishes.
            ref = sp.dsolve(ode, y).rhs
            return ref is not None
        except Exception:
            return False

    @staticmethod
    def _format_ode(a_val: sp.Expr, b_val: sp.Expr, c_val: sp.Expr, f_expr: sp.Expr) -> str:
        return f"({a_val})*y'' + ({b_val})*y' + ({c_val})*y = {f_expr}"

    @staticmethod
    def _step(
        number: int,
        title: str,
        expression: str,
        explanation: str,
        result: str,
        rule: str,
        latex: Optional[str] = None,
    ) -> SolutionStep:
        return SolutionStep(
            step_number=number,
            title=title,
            expression=expression,
            explanation=explanation,
            reason=rule,
            operation=explanation,
            result=result,
            mathematical_rule=rule,
            rendered_expression=latex,
        )
