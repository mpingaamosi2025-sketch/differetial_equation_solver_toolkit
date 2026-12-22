"""
Practical dynamics models for Part C, featuring Newton's Law of Cooling as the
default model and supporting all four assignment applications.
"""

from typing import Any, Dict, List, Tuple

import numpy as np

from engine.numerical_methods import (
    compute_max_error,
    cross_check_with_scipy,
    euler_method,
    rk4_method,
)
from models.solver_results import DynamicsComparisonResult, NumericalRunResult


ACCURACY_EXPLANATION = (
    "Fourth-order Runge-Kutta (RK4) is dramatically more accurate than Euler's method "
    "for the same step size because Euler uses only a single initial slope per step "
    "(global error O(h)), whereas RK4 takes a weighted average of four slope evaluations "
    "across each interval (global error O(h^4)). Halving h reduces Euler error by about "
    "2x, but reduces RK4 error by roughly 16x."
)


# Metadata and default assignment parameters for all 4 Part C models.
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "newton_cooling": {
        "name": "Newton's Law of Cooling (Featured Default)",
        "short_name": "Newton's Law of Cooling",
        "fields": [
            ("T0", "Initial Temp T(0) (deg C)", "90"),
            ("T_env", "Surrounding Temp T_env (deg C)", "25"),
            ("t_ref", "Reference Time t_ref (min)", "10"),
            ("T_ref", "Temp at t_ref (deg C)", "60"),
            ("t_end", "Target Time t_end (min)", "30"),
        ],
        "default_h1": "2.0",
        "default_h2": "0.5",
    },
    "rate_of_mixtures": {
        "name": "Rate of Mixtures (Salt Tank)",
        "short_name": "Rate of Mixtures",
        "fields": [
            ("V", "Tank Volume V (L)", "100"),
            ("S0", "Initial Salt S(0) (kg)", "5"),
            ("r", "Flow Rate r (L/min)", "4"),
            ("t_end", "Duration t_end (min)", "50"),
        ],
        "default_h1": "5.0",
        "default_h2": "1.0",
    },
    "population_dynamics": {
        "name": "Population Dynamics",
        "short_name": "Population Dynamics",
        "fields": [
            ("P0", "Initial Population P(0)", "1000"),
            ("t_double", "Doubling Time (hours)", "5"),
            ("t_end", "Target Time t_end (hours)", "24"),
        ],
        "default_h1": "2.0",
        "default_h2": "0.5",
    },
    "mechanical_vibration": {
        "name": "Mechanical Vibration (Mass-Spring-Damper)",
        "short_name": "Mechanical Vibration",
        "fields": [
            ("m", "Mass m (kg)", "1"),
            ("c", "Damping c (N*s/m)", "2"),
            ("k", "Stiffness k (N/m)", "5"),
            ("y0", "Initial Displacement y(0) (m)", "1"),
            ("v0", "Initial Velocity y'(0) (m/s)", "0"),
            ("t_end", "Duration t_end (s)", "6"),
        ],
        "default_h1": "0.2",
        "default_h2": "0.05",
    },
}


class DynamicsModelSolver:
    """Solve any of the four Part C practical dynamics problems analytically and numerically."""

    @staticmethod
    def _parse_float(params: Dict[str, Any], key: str, label: str) -> float:
        if key not in params or str(params[key]).strip() == "":
            raise ValueError(f"{label} is required.")
        try:
            value = float(params[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a numeric value (got {params[key]!r}).") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
        return value

    def solve(
        self,
        model_key: str,
        params: Dict[str, Any],
        h1: Any,
        h2: Any,
    ) -> DynamicsComparisonResult:
        """Dispatch to the selected dynamics model and return full analytical + numerical results."""
        if model_key not in MODEL_SPECS:
            return DynamicsComparisonResult(
                success=False,
                model_key=model_key,
                model_name="Unknown Model",
                ode_formulation="",
                error_message=f"Unsupported dynamics model {model_key!r}.",
            )

        try:
            step1 = self._parse_float({"h1": h1}, "h1", "Step size h1")
            step2 = self._parse_float({"h2": h2}, "h2", "Step size h2")
            if step1 <= 0 or step2 <= 0:
                raise ValueError("Both step sizes h1 and h2 must be positive numbers.")
            if abs(step1 - step2) < 1e-12:
                raise ValueError("Choose two distinct step sizes h1 and h2 for comparison.")

            if model_key == "newton_cooling":
                return self._solve_newton_cooling(params, step1, step2)
            if model_key == "rate_of_mixtures":
                return self._solve_rate_of_mixtures(params, step1, step2)
            if model_key == "population_dynamics":
                return self._solve_population_dynamics(params, step1, step2)
            return self._solve_mechanical_vibration(params, step1, step2)
        except ValueError as exc:
            return DynamicsComparisonResult(
                success=False,
                model_key=model_key,
                model_name=MODEL_SPECS[model_key]["short_name"],
                ode_formulation="",
                error_message=str(exc),
            )

    def _run_numerical_suite(
        self,
        rhs,
        exact_func,
        t0: float,
        y0,
        t_end: float,
        h1: float,
        h2: float,
    ) -> Tuple[np.ndarray, np.ndarray, List[NumericalRunResult], float]:
        """Execute custom Euler & RK4 for both step sizes plus SciPy cross-check."""
        t_dense = np.linspace(t0, t_end, 400)
        y_exact_dense = np.asarray(exact_func(t_dense), dtype=float)

        runs: List[NumericalRunResult] = []
        for method_name, solver_fn in [("Euler", euler_method), ("RK4", rk4_method)]:
            for h in (h1, h2):
                t_vals, y_vals = solver_fn(rhs, t0, y0, t_end, h)
                y_scalar = y_vals[:, 0] if y_vals.ndim > 1 else y_vals
                max_err, err_t = compute_max_error(t_vals, y_vals, exact_func)
                runs.append(
                    NumericalRunResult(
                        method_name=method_name,
                        step_size=h,
                        t_values=t_vals,
                        y_values=y_scalar,
                        max_error=max_err,
                        max_error_time=err_t,
                        final_value=float(y_scalar[-1]),
                    )
                )

        scipy_diff = cross_check_with_scipy(rhs, t0, y0, t_dense, exact_func)
        return t_dense, y_exact_dense, runs, scipy_diff

    def _solve_newton_cooling(
        self, params: Dict[str, Any], h1: float, h2: float
    ) -> DynamicsComparisonResult:
        T0 = self._parse_float(params, "T0", "Initial temperature T(0)")
        T_env = self._parse_float(params, "T_env", "Surrounding temperature T_env")
        t_ref = self._parse_float(params, "t_ref", "Reference time t_ref")
        T_ref = self._parse_float(params, "T_ref", "Reference temperature T(t_ref)")
        t_end = self._parse_float(params, "t_end", "Target time t_end")

        if t_ref <= 0:
            raise ValueError("Reference time t_ref must be greater than 0.")
        if t_end <= 0:
            raise ValueError("Target time t_end must be greater than 0.")
        if abs(T0 - T_env) < 1e-12:
            raise ValueError("Initial temperature T(0) must differ from surrounding temperature T_env.")

        ratio = (T_ref - T_env) / (T0 - T_env)
        if ratio <= 0 or ratio >= 1:
            raise ValueError(
                "Reference temperature T(t_ref) must lie strictly between T(0) and T_env for cooling/warming."
            )

        # Cooling constant k determined from T(t_ref) = T_env + (T0 - T_env)*exp(-k*t_ref).
        k = -np.log(ratio) / t_ref
        delta_T0 = T0 - T_env

        def rhs(_t, T):
            return -k * (T - T_env)

        def exact(t):
            return T_env + delta_T0 * np.exp(-k * t)

        t_dense, y_exact_dense, runs, scipy_diff = self._run_numerical_suite(
            rhs, exact, 0.0, T0, t_end, h1, h2
        )
        target_temp = float(exact(t_end))

        return DynamicsComparisonResult(
            success=True,
            model_key="newton_cooling",
            model_name="Newton's Law of Cooling",
            ode_formulation=(
                f"dT/dt = -k(T - {T_env:g}),  T(0) = {T0:g} deg C,  T({t_ref:g}) = {T_ref:g} deg C  "
                f"=>  k = {k:.6f} min^-1"
            ),
            assumptions=[
                "The surrounding ambient temperature T_env remains constant throughout cooling.",
                "The sample has uniform internal temperature (lumped-capacitance assumption).",
                "Heat loss rate is directly proportional to the temperature difference (T - T_env).",
            ],
            parameters_summary={
                "T(0)": f"{T0:g} deg C",
                "T_env": f"{T_env:g} deg C",
                "Calibration": f"T({t_ref:g}) = {T_ref:g} deg C",
                "Cooling constant k": f"{k:.6f} min^-1",
                "Step sizes": f"h1 = {h1:g} min, h2 = {h2:g} min",
            },
            analytical_formula=f"T(t) = {T_env:g} + {delta_T0:g}*exp(-{k:.6f}*t)",
            analytical_latex=rf"T(t) = {T_env:g} + {delta_T0:g}\,e^{{-{k:.6f}t}}",
            target_label=f"Temperature at t = {t_end:g} min",
            target_value=target_temp,
            target_unit="deg C",
            x_label="Time t (minutes)",
            y_label="Temperature T(t) (°C)",
            plot_title="Newton's Law of Cooling: Analytical vs. Euler and RK4",
            t_dense=t_dense,
            y_exact_dense=y_exact_dense,
            runs=runs,
            scipy_max_diff=scipy_diff,
            accuracy_explanation=ACCURACY_EXPLANATION,
            interpretation=(
                f"After {t_end:g} minutes, the sample cools from {T0:g} °C to {target_temp:.2f} °C. "
                f"Its cooling rate slows down over time as the temperature approaches the {T_env:g} °C surroundings."
            ),
        )

    def _solve_rate_of_mixtures(
        self, params: Dict[str, Any], h1: float, h2: float
    ) -> DynamicsComparisonResult:
        V = self._parse_float(params, "V", "Tank volume V")
        S0 = self._parse_float(params, "S0", "Initial salt S(0)")
        r = self._parse_float(params, "r", "Flow rate r")
        t_end = self._parse_float(params, "t_end", "Duration t_end")

        if V <= 0 or r <= 0 or t_end <= 0:
            raise ValueError("Tank volume V, flow rate r, and duration t_end must be positive.")
        if S0 < 0:
            raise ValueError("Initial salt mass S(0) cannot be negative.")

        rate = r / V

        def rhs(_t, S):
            return -rate * S

        def exact(t):
            return S0 * np.exp(-rate * t)

        t_dense, y_exact_dense, runs, scipy_diff = self._run_numerical_suite(
            rhs, exact, 0.0, S0, t_end, h1, h2
        )
        target_salt = float(exact(t_end))

        return DynamicsComparisonResult(
            success=True,
            model_key="rate_of_mixtures",
            model_name="Rate of Mixtures (Salt Tank)",
            ode_formulation=f"dS/dt = -({r:g}/{V:g})*S = -{rate:.4f}*S,  S(0) = {S0:g} kg",
            assumptions=[
                "The mixture in the tank is instantaneously and thoroughly mixed at all times.",
                "Inflow rate of pure water equals outflow rate, keeping tank volume V constant.",
                "Incoming water contains zero salt (concentration = 0 kg/L).",
            ],
            parameters_summary={
                "Volume V": f"{V:g} L",
                "Initial salt S(0)": f"{S0:g} kg",
                "Flow rate r": f"{r:g} L/min",
                "Decay rate r/V": f"{rate:.4f} min^-1",
                "Step sizes": f"h1 = {h1:g} min, h2 = {h2:g} min",
            },
            analytical_formula=f"S(t) = {S0:g}*exp(-{rate:.4f}*t)",
            analytical_latex=rf"S(t) = {S0:g}\,e^{{-{rate:.4f}t}}",
            target_label=f"Salt in tank at t = {t_end:g} min",
            target_value=target_salt,
            target_unit="kg",
            x_label="Time t (minutes)",
            y_label="Salt Mass S(t) (kg)",
            plot_title="Salt Tank Mixing Model: Analytical vs. Euler and RK4",
            t_dense=t_dense,
            y_exact_dense=y_exact_dense,
            runs=runs,
            scipy_max_diff=scipy_diff,
            accuracy_explanation=ACCURACY_EXPLANATION,
            interpretation=(
                f"After {t_end:g} minutes of flushing with pure water, the salt decreases exponentially "
                f"from {S0:g} kg to {target_salt:.3f} kg, approaching 0 kg in the long run."
            ),
        )

    def _solve_population_dynamics(
        self, params: Dict[str, Any], h1: float, h2: float
    ) -> DynamicsComparisonResult:
        P0 = self._parse_float(params, "P0", "Initial population P(0)")
        t_double = self._parse_float(params, "t_double", "Doubling time")
        t_end = self._parse_float(params, "t_end", "Target time t_end")

        if P0 <= 0 or t_double <= 0 or t_end <= 0:
            raise ValueError("Initial population, doubling time, and target time must be positive.")

        k = np.log(2.0) / t_double

        def rhs(_t, P):
            return k * P

        def exact(t):
            return P0 * np.exp(k * t)

        t_dense, y_exact_dense, runs, scipy_diff = self._run_numerical_suite(
            rhs, exact, 0.0, P0, t_end, h1, h2
        )
        target_pop = float(exact(t_end))

        return DynamicsComparisonResult(
            success=True,
            model_key="population_dynamics",
            model_name="Population Dynamics",
            ode_formulation=f"dP/dt = k*P,  P(0) = {P0:g},  doubling time = {t_double:g} h  =>  k = {k:.6f} h^-1",
            assumptions=[
                "Resources and space are unlimited over the modeled time window (Malthusian growth).",
                "Birth and death rates remain constant, yielding a constant relative growth rate k.",
                "Population is treated as a continuous differentiable function of time.",
            ],
            parameters_summary={
                "Initial P(0)": f"{P0:g}",
                "Doubling time": f"{t_double:g} hours",
                "Growth rate k": f"{k:.6f} h^-1",
                "Step sizes": f"h1 = {h1:g} h, h2 = {h2:g} h",
            },
            analytical_formula=f"P(t) = {P0:g}*exp({k:.6f}*t)",
            analytical_latex=rf"P(t) = {P0:g}\,e^{{{k:.6f}t}}",
            target_label=f"Population at t = {t_end:g} hours",
            target_value=target_pop,
            target_unit="individuals",
            x_label="Time t (hours)",
            y_label="Population P(t) (individuals)",
            plot_title="Population Growth Model: Analytical vs. Euler and RK4",
            t_dense=t_dense,
            y_exact_dense=y_exact_dense,
            runs=runs,
            scipy_max_diff=scipy_diff,
            accuracy_explanation=ACCURACY_EXPLANATION,
            interpretation=(
                f"Under exponential growth doubling every {t_double:g} hours, the population increases "
                f"from {P0:g} to approximately {target_pop:,.1f} after {t_end:g} hours."
            ),
        )

    def _solve_mechanical_vibration(
        self, params: Dict[str, Any], h1: float, h2: float
    ) -> DynamicsComparisonResult:
        m = self._parse_float(params, "m", "Mass m")
        c = self._parse_float(params, "c", "Damping c")
        k = self._parse_float(params, "k", "Stiffness k")
        y0 = self._parse_float(params, "y0", "Initial displacement y(0)")
        v0 = self._parse_float(params, "v0", "Initial velocity y'(0)")
        t_end = self._parse_float(params, "t_end", "Duration t_end")

        if m <= 0 or k <= 0 or t_end <= 0:
            raise ValueError("Mass m, stiffness k, and duration t_end must be positive.")
        if c < 0:
            raise ValueError("Damping coefficient c cannot be negative.")

        # Convert 2nd-order m*y'' + c*y' + k*y = 0 to 1st-order state system [y, y'].
        def rhs(_t, state):
            y_val, v_val = state[0], state[1]
            return np.array([v_val, -(c * v_val + k * y_val) / m], dtype=float)

        disc = c**2 - 4.0 * m * k
        if disc < -1e-12:
            alpha = -c / (2.0 * m)
            omega = np.sqrt(-disc) / (2.0 * m)
            A = y0
            B = (v0 - alpha * y0) / omega
            exact = lambda t: np.exp(alpha * t) * (A * np.cos(omega * t) + B * np.sin(omega * t))
            formula = f"y(t) = exp({alpha:g}*t)*({A:g}*cos({omega:g}*t) + {B:g}*sin({omega:g}*t))"
            latex = rf"y(t) = e^{{{alpha:g}t}}\left({A:g}\cos({omega:g}t) + {B:g}\sin({omega:g}t)\right)"
            regime = "underdamped (oscillatory decay)"
        elif abs(disc) <= 1e-12:
            r_val = -c / (2.0 * m)
            A = y0
            B = v0 - r_val * y0
            exact = lambda t: (A + B * t) * np.exp(r_val * t)
            formula = f"y(t) = ({A:g} + {B:g}*t)*exp({r_val:g}*t)"
            latex = rf"y(t) = ({A:g} + {B:g}t)\,e^{{{r_val:g}t}}"
            regime = "critically damped"
        else:
            sqrt_d = np.sqrt(disc)
            r1 = (-c + sqrt_d) / (2.0 * m)
            r2 = (-c - sqrt_d) / (2.0 * m)
            C1 = (v0 - r2 * y0) / (r1 - r2)
            C2 = y0 - C1
            exact = lambda t: C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
            formula = f"y(t) = {C1:.4f}*exp({r1:.4f}*t) + {C2:.4f}*exp({r2:.4f}*t)"
            latex = rf"y(t) = {C1:.4f}e^{{{r1:.4f}t}} + {C2:.4f}e^{{{r2:.4f}t}}"
            regime = "overdamped"

        t_dense, y_exact_dense, runs, scipy_diff = self._run_numerical_suite(
            rhs, exact, 0.0, np.array([y0, v0], dtype=float), t_end, h1, h2
        )
        target_disp = float(exact(t_end))

        return DynamicsComparisonResult(
            success=True,
            model_key="mechanical_vibration",
            model_name="Mechanical Vibration (Mass-Spring-Damper)",
            ode_formulation=(
                f"{m:g}*y'' + {c:g}*y' + {k:g}*y = 0,  y(0) = {y0:g} m,  y'(0) = {v0:g} m/s"
            ),
            assumptions=[
                "The spring obeys Hooke's law linearly (F_s = -k*y) within the displacement range.",
                "Damping force is linear viscous damping proportional to velocity (F_d = -c*y').",
                "No external forcing acts on the mass (free damped vibration).",
            ],
            parameters_summary={
                "Mass m": f"{m:g} kg",
                "Damping c": f"{c:g} N*s/m",
                "Stiffness k": f"{k:g} N/m",
                "Initial state": f"y(0) = {y0:g} m, y'(0) = {v0:g} m/s",
                "Step sizes": f"h1 = {h1:g} s, h2 = {h2:g} s",
            },
            analytical_formula=formula,
            analytical_latex=latex,
            target_label=f"Displacement at t = {t_end:g} s",
            target_value=target_disp,
            target_unit="m",
            x_label="Time t (seconds)",
            y_label="Displacement y(t) (m)",
            plot_title="Damped Mass-Spring Vibration: Analytical vs. Euler and RK4",
            t_dense=t_dense,
            y_exact_dense=y_exact_dense,
            runs=runs,
            scipy_max_diff=scipy_diff,
            accuracy_explanation=ACCURACY_EXPLANATION,
            interpretation=(
                f"The mass-spring system is {regime}, settling toward equilibrium y = 0 m "
                f"with displacement y({t_end:g}) = {target_disp:.5f} m."
            ),
        )
