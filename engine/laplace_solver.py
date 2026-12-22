"""Laplace transform initial value problem solver (Part D)."""

from typing import List, Optional, Union

import numpy as np
import sympy as sp

from engine.parser import Parser
from engine.verifier import Verifier
from models.solution_step import SolutionStep
from models.solver_results import LaplaceResult


NumberInput = Union[int, float, sp.Expr, str]


class LaplaceSolver:
    """
    Solve linear constant-coefficient IVPs via the Laplace transform:
        a*y''(t) + b*y'(t) + c*y(t) = f(t),  y(0) = y0,  y'(0) = v0
    (Supports both 2nd-order a != 0 and 1st-order a = 0, b != 0.)
    """

    def __init__(self):
        self.parser = Parser()
        self.verifier = Verifier()
        self.t = sp.Symbol("t", real=True, nonnegative=True)
        self.s = sp.Symbol("s")
        self.Y = sp.Symbol("Y(s)")

    def solve(
        self,
        a: NumberInput = 1,
        b: NumberInput = 3,
        c: NumberInput = 2,
        forcing: Union[str, sp.Expr] = "2",
        y0: NumberInput = 0,
        v0: Optional[NumberInput] = 0,
        t_max: NumberInput = 6.0,
    ) -> LaplaceResult:
        """Transform ODE to s-domain, decompose via partial fractions, invert, verify, and sample."""
        steps: List[SolutionStep] = []

        # 1. Validate numeric inputs and parse forcing function f(t).
        try:
            a_val = self._parse_coeff(a, "Coefficient a")
            b_val = self._parse_coeff(b, "Coefficient b")
            c_val = self._parse_coeff(c, "Coefficient c")
            if sp.simplify(a_val) == 0 and sp.simplify(b_val) == 0:
                raise ValueError("At least one of coefficients a or b must be non-zero.")

            if isinstance(forcing, sp.Expr):
                f_expr = forcing.subs(sp.Symbol("t", real=True), self.t)
            else:
                f_parsed = self.parser.parse_forcing_expression(str(forcing), var_name="t")
                f_expr = f_parsed.subs(sp.Symbol("t", real=True), self.t)

            y0_val = self._parse_coeff(y0, "Initial value y(0)")
            is_second_order = sp.simplify(a_val) != 0
            if is_second_order:
                if v0 is None or (isinstance(v0, str) and not v0.strip()):
                    raise ValueError("Initial derivative y'(0) is required for a second-order Laplace IVP.")
                v0_val = self._parse_coeff(v0, "Initial derivative y'(0)")
            else:
                v0_val = None

            t_end_expr = self._parse_coeff(t_max, "Plot end time t_max")
            t_end = float(t_end_expr.evalf())
            if not np.isfinite(t_end) or t_end <= 0:
                raise ValueError("Plot end time t_max must be a positive finite number.")
        except ValueError as exc:
            return LaplaceResult(
                success=False,
                equation_display=f"({a})y'' + ({b})y' + ({c})y = {forcing}",
                error_message=str(exc),
                steps=[
                    self._step(
                        1,
                        "Input Validation Error",
                        f"a={a}, b={b}, c={c}, f(t)={forcing}",
                        str(exc),
                        "Invalid input",
                        "Provide numeric coefficients, valid f(t), and numeric initial conditions.",
                    )
                ],
            )

        if is_second_order:
            eq_display = f"({a_val})*y'' + ({b_val})*y' + ({c_val})*y = {f_expr}"
            ic_display = f"y(0) = {y0_val}, y'(0) = {v0_val}"
        else:
            eq_display = f"({b_val})*y' + ({c_val})*y = {f_expr}"
            ic_display = f"y(0) = {y0_val}"

        # 2. Take the Laplace transform of the forcing function F(s) = L{f(t)}.
        try:
            F_s = sp.laplace_transform(f_expr, self.t, self.s, noconds=True)
            if F_s.has(sp.LaplaceTransform):
                raise ValueError(f"SymPy could not find a closed-form Laplace transform for f(t) = {f_expr}.")
            F_s = sp.simplify(F_s)
        except Exception as exc:
            return LaplaceResult(
                success=False,
                equation_display=eq_display,
                initial_conditions_display=ic_display,
                error_message=f"Laplace transform of f(t) failed: {exc}",
            )

        # 3. Apply derivative transform identities:
        #    L{y''} = s^2*Y(s) - s*y(0) - y'(0),  L{y'} = s*Y(s) - y(0).
        char_poly_s = a_val * self.s**2 + b_val * self.s + c_val
        ic_rhs_terms = (a_val * (self.s * y0_val + v0_val) + b_val * y0_val) if is_second_order else (b_val * y0_val)
        lhs_transformed = char_poly_s * self.Y - ic_rhs_terms
        transformed_eq = sp.Eq(lhs_transformed, F_s, evaluate=False)
        transformed_str = f"({char_poly_s})*Y(s) - ({ic_rhs_terms}) = {F_s}" if ic_rhs_terms != 0 else f"({char_poly_s})*Y(s) = {F_s}"
        transformed_latex = sp.latex(transformed_eq)

        steps.append(
            self._step(
                1,
                "Take the Laplace Transform",
                transformed_str,
                (
                    f"Apply L{{y''}} = s^2 Y(s) - s y(0) - y'(0), L{{y'}} = s Y(s) - y(0), "
                    f"and L{{{f_expr}}} = {F_s} with {ic_display}."
                ),
                transformed_str,
                "Linearity and derivative properties of the Laplace transform",
                transformed_latex,
            )
        )

        # 4. Solve algebraically for Y(s).
        Y_s = sp.factor(sp.together((F_s + ic_rhs_terms) / char_poly_s))
        Y_s_str = f"Y(s) = {Y_s}"
        Y_s_latex = f"Y(s) = {sp.latex(Y_s)}"
        steps.append(
            self._step(
                2,
                "Solve Algebraically for Y(s)",
                Y_s_str,
                "Isolate Y(s) by dividing by the characteristic polynomial in s.",
                Y_s_str,
                "Algebraic isolation in the s-domain",
                Y_s_latex,
            )
        )

        # 5. Compute partial fraction decomposition of Y(s).
        try:
            Y_pf = sp.apart(sp.together(Y_s), self.s)
        except Exception:
            Y_pf = Y_s
        Y_pf_str = f"Y(s) = {Y_pf}"
        Y_pf_latex = f"Y(s) = {sp.latex(Y_pf)}"
        steps.append(
            self._step(
                3,
                "Partial Fraction Decomposition",
                Y_pf_str,
                "Decompose Y(s) into simpler rational terms whose inverse Laplace transforms are standard.",
                Y_pf_str,
                "Partial fractions in s",
                Y_pf_latex,
            )
        )

        # 6. Take the inverse Laplace transform to obtain y(t) for t >= 0.
        try:
            y_t_raw = sp.inverse_laplace_transform(Y_pf, self.s, self.t)
            if y_t_raw.has(sp.InverseLaplaceTransform):
                y_t_raw = sp.inverse_laplace_transform(Y_s, self.s, self.t)
            if y_t_raw.has(sp.InverseLaplaceTransform):
                raise ValueError("Could not evaluate a closed-form inverse Laplace transform.")
            # On the causal domain t >= 0, replace Heaviside(t) with 1 for clean display.
            y_t = sp.simplify(y_t_raw.xreplace({sp.Heaviside(self.t): sp.Integer(1)}))
        except Exception as exc:
            return LaplaceResult(
                success=False,
                equation_display=eq_display,
                initial_conditions_display=ic_display,
                transformed_equation_str=transformed_str,
                transformed_equation_latex=transformed_latex,
                Y_s_expr=Y_s,
                Y_s_str=Y_s_str,
                Y_s_latex=Y_s_latex,
                partial_fractions_expr=Y_pf,
                partial_fractions_str=Y_pf_str,
                partial_fractions_latex=Y_pf_latex,
                error_message=f"Inverse Laplace transform failed: {exc}",
                steps=steps,
            )

        y_t_str = f"y(t) = {y_t}"
        y_t_latex = f"y(t) = {sp.latex(y_t)}"
        steps.append(
            self._step(
                4,
                "Compute Inverse Laplace Transform",
                y_t_str,
                "Invert each partial-fraction term back to the time domain for t >= 0.",
                y_t_str,
                "Inverse Laplace transform table / linearity",
                y_t_latex,
            )
        )

        # 7. Verify y(t) satisfies the original ODE and initial conditions.
        ic_check = (sp.Integer(0), y0_val, v0_val if is_second_order else None)
        verified, verif_details = self.verifier.verify_second_order(
            a_val, b_val, c_val, f_expr, y_t, self.t, ic_check
        )
        steps.append(
            self._step(
                5,
                "Verify Solution and Initial Conditions",
                y_t_str,
                verif_details,
                "Verified" if verified else "Verification Failed",
                "Direct substitution into the ODE and initial conditions at t = 0",
                y_t_latex,
            )
        )

        # 8. Analyze long-term behaviour as t -> infinity.
        limit_str, behaviour_desc, steady_state = self._analyze_long_term(y_t)
        steps.append(
            self._step(
                6,
                "Analyze Long-Term Behaviour (t -> oo)",
                f"lim_(t->oo) y(t) = {limit_str}",
                behaviour_desc,
                limit_str,
                "Asymptotic limit as t approaches infinity",
                rf"\lim_{{t \to \infty}} y(t) = {sp.latex(sp.sympify(limit_str)) if self._is_sympifiable(limit_str) else limit_str}",
            )
        )

        # 9. Sample y(t) on [0, t_end] for plotting.
        t_values = np.linspace(0.0, t_end, 400)
        try:
            y_func_num = sp.lambdify(self.t, y_t, modules="numpy")
            raw_vals = y_func_num(t_values)
            if np.ndim(raw_vals) == 0:
                y_values = np.full_like(t_values, float(np.real(raw_vals)), dtype=float)
            else:
                y_values = np.asarray(np.real(raw_vals), dtype=float)
        except Exception:
            y_values = np.array([float(sp.re(y_t.subs(self.t, tv).evalf())) for tv in t_values], dtype=float)

        return LaplaceResult(
            success=verified,
            equation_display=eq_display,
            initial_conditions_display=ic_display,
            transformed_equation_str=transformed_str,
            transformed_equation_latex=transformed_latex,
            Y_s_expr=Y_s,
            Y_s_str=Y_s_str,
            Y_s_latex=Y_s_latex,
            partial_fractions_expr=Y_pf,
            partial_fractions_str=Y_pf_str,
            partial_fractions_latex=Y_pf_latex,
            y_t_expr=y_t,
            y_t_str=y_t_str,
            y_t_latex=y_t_latex,
            verified=verified,
            verification_details=verif_details,
            long_term_limit=limit_str,
            long_term_behaviour=behaviour_desc,
            t_range=(0.0, t_end),
            t_values=t_values,
            y_values=y_values,
            steady_state_value=steady_state,
            steps=steps,
            error_message="" if verified else verif_details,
        )

    def _analyze_long_term(self, y_t: sp.Expr):
        """Compute lim_{t->oo} y(t) and return (limit_text, explanation, steady_state_float)."""
        try:
            lim = sp.limit(y_t, self.t, sp.oo)
        except Exception:
            return "Indeterminate", "Long-term limit could not be evaluated symbolically.", None

        if isinstance(lim, sp.AccumBounds) or lim.has(sp.AccumBounds):
            return (
                f"Oscillates ({lim})",
                f"As t -> oo, y(t) remains bounded and oscillates indefinitely ({lim}).",
                None,
            )
        if lim in (sp.oo, -sp.oo, sp.zoo):
            return (
                str(lim),
                f"As t -> oo, y(t) grows without bound toward {lim} (unstable response).",
                None,
            )
        if lim.is_number and lim.is_real is not False:
            steady = float(sp.re(lim.evalf()))
            return (
                str(sp.simplify(lim)),
                (
                    f"As t -> oo, all decaying transient terms vanish and y(t) approaches the steady-state "
                    f"value {sp.simplify(lim)} asymptotically (stable response)."
                ),
                steady,
            )
        return str(lim), f"As t -> oo, y(t) approaches {lim}.", None

    def _parse_coeff(self, value: NumberInput, name: str) -> sp.Expr:
        if isinstance(value, sp.Expr):
            if value.free_symbols or value.is_real is False:
                raise ValueError(f"{name} must be a real number.")
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return sp.nsimplify(value, rational=True) if isinstance(value, float) else sp.Integer(value)
        return self.parser.parse_number(str(value), name)

    @staticmethod
    def _is_sympifiable(text: str) -> bool:
        try:
            sp.sympify(text)
            return True
        except Exception:
            return False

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
