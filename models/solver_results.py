"""Structured result models returned by the ODE Solver Toolkit engines."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

from models.solution_step import SolutionStep


@dataclass
class FirstOrderResult:
    """Complete result for a first-order ODE or initial value problem (Part A)."""

    success: bool
    equation_str: str
    equation_type: str
    method: str
    general_solution: str
    particular_solution: Optional[str] = None
    final_solution: str = ""
    verified: bool = False
    verification_details: str = ""
    initial_conditions: List[Tuple[sp.Expr, sp.Expr]] = field(default_factory=list)
    steps: List[SolutionStep] = field(default_factory=list)
    error_message: str = ""


@dataclass
class SecondOrderResult:
    """Complete result for a constant-coefficient second-order ODE (Part B)."""

    success: bool
    equation_display: str
    a: Optional[sp.Expr] = None
    b: Optional[sp.Expr] = None
    c: Optional[sp.Expr] = None
    forcing_expr: Optional[sp.Expr] = None
    characteristic_equation: str = ""
    discriminant: Optional[sp.Expr] = None
    roots: List[sp.Expr] = field(default_factory=list)
    root_case: str = ""
    complementary_solution: str = ""
    particular_integral: Optional[str] = None
    general_solution: str = ""
    particular_solution: Optional[str] = None
    solution_expr: Optional[sp.Expr] = None
    general_expr: Optional[sp.Expr] = None
    verified: bool = False
    verification_details: str = ""
    dsolve_agreement: bool = False
    steps: List[SolutionStep] = field(default_factory=list)
    error_message: str = ""


@dataclass
class NumericalRunResult:
    """Output of a single Euler or RK4 numerical integration run (Part C)."""

    method_name: str
    step_size: float
    t_values: np.ndarray
    y_values: np.ndarray
    max_error: float
    max_error_time: float
    final_value: float


@dataclass
class DynamicsComparisonResult:
    """Analytical and numerical comparison for a practical dynamics model (Part C)."""

    success: bool
    model_key: str
    model_name: str
    ode_formulation: str
    assumptions: List[str] = field(default_factory=list)
    parameters_summary: Dict[str, str] = field(default_factory=dict)
    analytical_formula: str = ""
    analytical_latex: str = ""
    target_label: str = ""
    target_value: float = 0.0
    target_unit: str = ""
    x_label: str = "Time t"
    y_label: str = "y(t)"
    plot_title: str = ""
    t_dense: Optional[np.ndarray] = None
    y_exact_dense: Optional[np.ndarray] = None
    runs: List[NumericalRunResult] = field(default_factory=list)
    scipy_max_diff: Optional[float] = None
    accuracy_explanation: str = ""
    interpretation: str = ""
    error_message: str = ""


@dataclass
class LaplaceResult:
    """Complete result for a Laplace transform initial value problem (Part D)."""

    success: bool
    equation_display: str
    initial_conditions_display: str = ""
    transformed_equation_str: str = ""
    transformed_equation_latex: str = ""
    Y_s_expr: Optional[sp.Expr] = None
    Y_s_str: str = ""
    Y_s_latex: str = ""
    partial_fractions_expr: Optional[sp.Expr] = None
    partial_fractions_str: str = ""
    partial_fractions_latex: str = ""
    y_t_expr: Optional[sp.Expr] = None
    y_t_str: str = ""
    y_t_latex: str = ""
    verified: bool = False
    verification_details: str = ""
    long_term_limit: str = ""
    long_term_behaviour: str = ""
    t_range: Tuple[float, float] = (0.0, 6.0)
    t_values: Optional[np.ndarray] = None
    y_values: Optional[np.ndarray] = None
    steady_state_value: Optional[float] = None
    steps: List[SolutionStep] = field(default_factory=list)
    error_message: str = ""
