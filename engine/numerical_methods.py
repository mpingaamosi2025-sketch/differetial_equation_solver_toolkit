"""
Custom numerical ODE solvers (Euler and 4th-order Runge-Kutta) for Part C.

Per assignment instruction 3.v, Euler and RK4 are implemented from scratch
without delegating to SciPy's solve_ivp. SciPy is used only in the optional
cross-check helper to independently validate our results.
"""

from typing import Callable, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp


StateLike = Union[float, np.ndarray]
MAX_ALLOWED_STEPS = 200_000


def _validate_integration_params(t0: float, t_end: float, h: float) -> None:
    """Validate time interval and step size before running numerical integration."""
    if not (np.isfinite(t0) and np.isfinite(t_end) and np.isfinite(h)):
        raise ValueError("Time bounds and step size must be finite numbers.")
    if t_end <= t0:
        raise ValueError(f"End time ({t_end}) must be greater than start time ({t0}).")
    if h <= 0:
        raise ValueError(f"Step size h must be strictly positive (got {h}).")
    if h > (t_end - t0):
        raise ValueError(
            f"Step size h ({h}) cannot exceed the total interval length ({t_end - t0})."
        )
    estimated_steps = int(np.ceil((t_end - t0) / h))
    if estimated_steps > MAX_ALLOWED_STEPS:
        raise ValueError(
            f"Step size h={h} requires {estimated_steps} steps (maximum allowed is {MAX_ALLOWED_STEPS})."
        )


def _build_time_grid(t0: float, t_end: float, h: float) -> np.ndarray:
    """Construct time grid from t0 to t_end with uniform step h (adjusting final step if needed)."""
    span = t_end - t0
    exact_steps = span / h
    rounded_steps = int(round(exact_steps))
    if abs(exact_steps - rounded_steps) < 1e-9 and rounded_steps >= 1:
        return np.linspace(t0, t_end, rounded_steps + 1, dtype=float)

    n_full = int(np.floor(exact_steps))
    t_grid = [t0 + i * h for i in range(n_full + 1)]
    if t_grid[-1] < t_end - 1e-12:
        t_grid.append(float(t_end))
    return np.array(t_grid, dtype=float)


def euler_method(
    rhs: Callable[[float, StateLike], StateLike],
    t0: float,
    y0: StateLike,
    t_end: float,
    h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve dy/dt = rhs(t, y) using the explicit forward Euler method:
        y_{n+1} = y_n + dt * rhs(t_n, y_n)

    Supports both scalar 1st-order ODEs and vector 1st-order systems (e.g., 2nd-order ODEs).
    Global truncation error is O(h).
    """
    _validate_integration_params(t0, t_end, h)
    t_values = _build_time_grid(t0, t_end, h)

    y0_arr = np.asarray(y0, dtype=float)
    is_scalar = y0_arr.ndim == 0

    if is_scalar:
        y_values = np.zeros(len(t_values), dtype=float)
        y_values[0] = float(y0_arr)
        for i in range(len(t_values) - 1):
            dt = t_values[i + 1] - t_values[i]
            slope = float(rhs(t_values[i], y_values[i]))
            y_values[i + 1] = y_values[i] + dt * slope
    else:
        y_values = np.zeros((len(t_values), y0_arr.shape[0]), dtype=float)
        y_values[0] = y0_arr
        for i in range(len(t_values) - 1):
            dt = t_values[i + 1] - t_values[i]
            slope = np.asarray(rhs(t_values[i], y_values[i]), dtype=float)
            y_values[i + 1] = y_values[i] + dt * slope

    return t_values, y_values


def rk4_method(
    rhs: Callable[[float, StateLike], StateLike],
    t0: float,
    y0: StateLike,
    t_end: float,
    h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve dy/dt = rhs(t, y) using the classical fourth-order Runge-Kutta (RK4) method:
        k1 = rhs(t_n, y_n)
        k2 = rhs(t_n + dt/2, y_n + (dt/2)*k1)
        k3 = rhs(t_n + dt/2, y_n + (dt/2)*k2)
        k4 = rhs(t_n + dt, y_n + dt*k3)
        y_{n+1} = y_n + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

    Supports both scalar ODEs and vector systems. Global truncation error is O(h^4).
    """
    _validate_integration_params(t0, t_end, h)
    t_values = _build_time_grid(t0, t_end, h)

    y0_arr = np.asarray(y0, dtype=float)
    is_scalar = y0_arr.ndim == 0

    if is_scalar:
        y_values = np.zeros(len(t_values), dtype=float)
        y_values[0] = float(y0_arr)
        for i in range(len(t_values) - 1):
            t_n = t_values[i]
            y_n = y_values[i]
            dt = t_values[i + 1] - t_n
            k1 = float(rhs(t_n, y_n))
            k2 = float(rhs(t_n + 0.5 * dt, y_n + 0.5 * dt * k1))
            k3 = float(rhs(t_n + 0.5 * dt, y_n + 0.5 * dt * k2))
            k4 = float(rhs(t_n + dt, y_n + dt * k3))
            y_values[i + 1] = y_n + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    else:
        y_values = np.zeros((len(t_values), y0_arr.shape[0]), dtype=float)
        y_values[0] = y0_arr
        for i in range(len(t_values) - 1):
            t_n = t_values[i]
            y_n = y_values[i]
            dt = t_values[i + 1] - t_n
            k1 = np.asarray(rhs(t_n, y_n), dtype=float)
            k2 = np.asarray(rhs(t_n + 0.5 * dt, y_n + 0.5 * dt * k1), dtype=float)
            k3 = np.asarray(rhs(t_n + 0.5 * dt, y_n + 0.5 * dt * k2), dtype=float)
            k4 = np.asarray(rhs(t_n + dt, y_n + dt * k3), dtype=float)
            y_values[i + 1] = y_n + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return t_values, y_values


def compute_max_error(
    t_values: np.ndarray,
    y_numerical: np.ndarray,
    exact_func: Callable[[np.ndarray], np.ndarray],
) -> Tuple[float, float]:
    """Return (max_abs_error, time_of_max_error) against the exact analytical solution."""
    exact_vals = np.asarray(exact_func(t_values), dtype=float)
    num_scalar = y_numerical[:, 0] if y_numerical.ndim > 1 else y_numerical
    abs_errors = np.abs(exact_vals - num_scalar)
    max_idx = int(np.argmax(abs_errors))
    return float(abs_errors[max_idx]), float(t_values[max_idx])


def cross_check_with_scipy(
    rhs: Callable[[float, StateLike], StateLike],
    t0: float,
    y0: StateLike,
    t_eval: np.ndarray,
    exact_func: Callable[[np.ndarray], np.ndarray],
) -> float:
    """
    Independent verification check using scipy.integrate.solve_ivp (Instruction 3.v).
    Returns max absolute difference between SciPy's high-accuracy solver and our exact solution.
    """
    y0_arr = np.atleast_1d(np.asarray(y0, dtype=float))
    is_scalar = np.asarray(y0).ndim == 0

    def wrapped_rhs(t, state):
        if is_scalar:
            return [float(rhs(t, float(state[0])))]
        return list(np.asarray(rhs(t, state), dtype=float))

    sol = solve_ivp(
        wrapped_rhs,
        (t0, float(t_eval[-1])),
        y0_arr,
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    exact_vals = np.asarray(exact_func(t_eval), dtype=float)
    return float(np.max(np.abs(sol.y[0] - exact_vals)))
