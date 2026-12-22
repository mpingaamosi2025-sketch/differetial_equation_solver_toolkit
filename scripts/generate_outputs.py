"""
Generate high-DPI labelled report graphs and the Part E.iii verification test table.

Run from the project root:
    python -m scripts.generate_outputs
"""

from pathlib import Path
from typing import Any, Dict, List

import sympy as sp

from engine.dynamics_models import DynamicsModelSolver
from engine.laplace_solver import LaplaceSolver
from engine.linear_solver import FirstOrderLinearSolver
from engine.plotter import (
    plot_dynamics_comparison,
    plot_laplace_response,
    plot_ode_solution,
)
from engine.second_order_solver import SecondOrderSolver
from engine.separable_solver import SeparableSolver


def build_test_table_rows() -> List[Dict[str, Any]]:
    """Run 8 representative test cases across Parts A–E and record expected vs. actual output."""
    x = sp.Symbol("x", real=True)
    t = sp.Symbol("t", real=True, nonnegative=True)

    rows: List[Dict[str, Any]] = []

    # Case 1: Part A — Separable IVP
    sep_res = SeparableSolver().solve_detailed("dy/dx = 2*x*y; y(0)=3")
    expected_1 = 3 * sp.exp(x**2)
    actual_1_ok = False
    if sep_res.success and sep_res.particular_solution:
        parsed_1 = SeparableSolver().parser.parse_expression(sep_res.particular_solution, allow_solution=True)
        actual_1_ok = sp.simplify(parsed_1.rhs - expected_1) == 0 and sep_res.verified
    rows.append({
        "id": 1,
        "part": "Part A (Separable IVP)",
        "input": "dy/dx = 2*x*y; y(0) = 3",
        "expected": "General: y = C*exp(x^2); Particular: y = 3*exp(x^2)",
        "output": f"General: {sep_res.general_solution}; Particular: {sep_res.particular_solution}",
        "passed": actual_1_ok,
    })

    # Case 2: Part A — First-Order Linear IVP
    lin_res = FirstOrderLinearSolver().solve_detailed("dy/dx + 2*y = exp(x); y(0)=1")
    expected_2 = sp.exp(x) / 3 + sp.Rational(2, 3) * sp.exp(-2 * x)
    actual_2_ok = False
    if lin_res.success and lin_res.particular_solution:
        parsed_2 = FirstOrderLinearSolver().parser.parse_expression(lin_res.particular_solution, allow_solution=True)
        actual_2_ok = sp.simplify(parsed_2.rhs - expected_2) == 0 and lin_res.verified
    rows.append({
        "id": 2,
        "part": "Part A (Linear IVP)",
        "input": "dy/dx + 2*y = exp(x); y(0) = 1",
        "expected": "y(x) = exp(x)/3 + (2/3)*exp(-2*x)",
        "output": f"{lin_res.particular_solution} (Verified: {lin_res.verified})",
        "passed": actual_2_ok,
    })

    # Case 3: Part B — Second-Order Distinct Real Roots with ICs
    so_solver = SecondOrderSolver()
    so_real = so_solver.solve(1, -3, 2, "0", x0=0, y0=1, v0=0)
    expected_3 = 2 * sp.exp(x) - sp.exp(2 * x)
    ok_3 = (
        so_real.success
        and "Distinct Real" in so_real.root_case
        and sp.simplify(so_real.solution_expr - expected_3) == 0
    )
    rows.append({
        "id": 3,
        "part": "Part B (2nd Order Distinct Real)",
        "input": "y'' - 3y' + 2y = 0; y(0)=1, y'(0)=0",
        "expected": "Roots r=2,1 (Distinct Real); y(x) = 2*exp(x) - exp(2*x)",
        "output": f"{so_real.root_case}; {so_real.particular_solution}",
        "passed": ok_3,
    })

    # Case 4: Part B — Second-Order Repeated Root
    so_rep = so_solver.solve(1, 4, 4, "0")
    ok_4 = so_rep.success and "Repeated Real" in so_rep.root_case and so_rep.verified
    rows.append({
        "id": 4,
        "part": "Part B (2nd Order Repeated Root)",
        "input": "y'' + 4y' + 4y = 0",
        "expected": "Root r=-2 (Repeated); y(x) = (C1 + C2*x)*exp(-2*x)",
        "output": f"{so_rep.root_case}; {so_rep.general_solution}",
        "passed": ok_4,
    })

    # Case 5: Part B — Second-Order Complex Conjugate Roots with ICs
    so_cmp = so_solver.solve(1, 2, 5, "0", x0=0, y0=1, v0=0)
    expected_5 = sp.exp(-x) * (sp.cos(2 * x) + sp.Rational(1, 2) * sp.sin(2 * x))
    ok_5 = (
        so_cmp.success
        and "Complex Conjugate" in so_cmp.root_case
        and sp.simplify(sp.expand((so_cmp.solution_expr - expected_5).rewrite(sp.exp))) == 0
    )
    rows.append({
        "id": 5,
        "part": "Part B (2nd Order Complex Roots)",
        "input": "y'' + 2y' + 5y = 0; y(0)=1, y'(0)=0",
        "expected": "Roots -1 +/- 2i; y(x) = exp(-x)*(cos(2x) + 0.5*sin(2x))",
        "output": f"{so_cmp.root_case}; {so_cmp.particular_solution}",
        "passed": ok_5,
    })

    # Case 6: Part C — Newton's Law of Cooling (Analytical + Custom Euler & RK4)
    dyn_res = DynamicsModelSolver().solve(
        "newton_cooling",
        {"T0": 90, "T_env": 25, "t_ref": 10, "T_ref": 60, "t_end": 30},
        h1=2.0,
        h2=0.5,
    )
    expected_T30 = 25.0 + 65.0 * (35.0 / 65.0) ** 3
    euler_h2_err = next(r.max_error for r in dyn_res.runs if r.method_name == "Euler" and r.step_size == 0.5)
    rk4_h2_err = next(r.max_error for r in dyn_res.runs if r.method_name == "RK4" and r.step_size == 0.5)
    ok_6 = (
        dyn_res.success
        and abs(dyn_res.target_value - expected_T30) < 1e-6
        and rk4_h2_err < euler_h2_err
        and rk4_h2_err < 1e-6
    )
    rows.append({
        "id": 6,
        "part": "Part C (Newton's Cooling Numerical)",
        "input": "T(0)=90, T_env=25, T(10)=60, t=30; h1=2.0, h2=0.5",
        "expected": f"T(30) = {expected_T30:.4f} deg C; RK4 error << Euler error",
        "output": f"T(30) = {dyn_res.target_value:.4f} deg C; Euler(0.5) err={euler_h2_err:.2e}, RK4(0.5) err={rk4_h2_err:.2e}",
        "passed": ok_6,
    })

    # Case 7: Part D — Laplace Transform IVP
    lap_res = LaplaceSolver().solve(1, 3, 2, "2", y0=0, v0=0, t_max=6.0)
    expected_7 = 1 - 2 * sp.exp(-t) + sp.exp(-2 * t)
    ok_7 = (
        lap_res.success
        and sp.simplify(lap_res.y_t_expr - expected_7) == 0
        and lap_res.long_term_limit == "1"
    )
    rows.append({
        "id": 7,
        "part": "Part D (Laplace Transform IVP)",
        "input": "y'' + 3y' + 2y = 2; y(0)=0, y'(0)=0",
        "expected": "Y(s)=1/s - 2/(s+1) + 1/(s+2); y(t)=1 - 2e^(-t) + e^(-2t); lim=1",
        "output": f"{lap_res.partial_fractions_str}; {lap_res.y_t_str}; lim={lap_res.long_term_limit}",
        "passed": ok_7,
    })

    # Case 8: Part E — Input Validation (Non-numeric / Invalid Input)
    invalid_res = so_solver.solve("abc", 3, 2, "0")
    ok_8 = (not invalid_res.success) and ("number" in invalid_res.error_message.lower() or "numeric" in invalid_res.error_message.lower())
    rows.append({
        "id": 8,
        "part": "Part E (Input Validation)",
        "input": "Second-order ODE with a = 'abc', b = 3, c = 2",
        "expected": "Rejected gracefully with clear numeric validation error",
        "output": invalid_res.error_message,
        "passed": ok_8,
    })

    return rows


def generate_all_outputs(output_root: Path = Path("outputs")) -> Dict[str, Any]:
    """Export all high-DPI labelled PNG graphs and the Markdown test table."""
    graphs_dir = output_root / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    saved_graphs: List[str] = []

    # 1. Part A sample graph
    lin_res = FirstOrderLinearSolver().solve_detailed("dy/dx + 2*y = exp(x); y(0)=1")
    lin_parsed = FirstOrderLinearSolver().parser.parse_expression(lin_res.particular_solution, allow_solution=True)
    p_a = graphs_dir / "part_a_first_order_ivp.png"
    plot_ode_solution(
        lin_parsed.rhs,
        sp.Symbol("x", real=True),
        x_range=(0.0, 3.0),
        title="Part A: First-Order Linear IVP (dy/dx + 2y = e^x, y(0) = 1)",
        xlabel="Independent Variable x (units)",
        ylabel="Solution y(x) (units)",
        save_path=p_a,
    )
    saved_graphs.append(p_a.as_posix())

    # 2. Part B sample graph
    so_res = SecondOrderSolver().solve(1, 2, 5, "0", x0=0, y0=1, v0=0)
    p_b = graphs_dir / "part_b_second_order_complex.png"
    plot_ode_solution(
        so_res.solution_expr,
        SecondOrderSolver().x,
        x_range=(0.0, 5.0),
        title="Part B: Second-Order ODE Solution (y'' + 2y' + 5y = 0, y(0)=1, y'(0)=0)",
        xlabel="Independent Variable x (units)",
        ylabel="Solution y(x) (units)",
        save_path=p_b,
    )
    saved_graphs.append(p_b.as_posix())

    # 3. Part C featured graph (Newton's Law of Cooling)
    dyn_res = DynamicsModelSolver().solve(
        "newton_cooling",
        {"T0": 90, "T_env": 25, "t_ref": 10, "T_ref": 60, "t_end": 30},
        h1=2.0,
        h2=0.5,
    )
    p_c = graphs_dir / "part_c_newton_cooling.png"
    plot_dynamics_comparison(dyn_res, save_path=p_c)
    saved_graphs.append(p_c.as_posix())

    # 4. Part D Laplace graph (0 <= t <= 6)
    lap_res = LaplaceSolver().solve(1, 3, 2, "2", y0=0, v0=0, t_max=6.0)
    p_d = graphs_dir / "part_d_laplace_response.png"
    plot_laplace_response(lap_res, save_path=p_d)
    saved_graphs.append(p_d.as_posix())

    # 5. Write Part E.iii test table and Part C error table to outputs/test_table.md
    rows = build_test_table_rows()
    passed_count = sum(1 for r in rows if r["passed"])

    md_lines = [
        "# ODE Solver Toolkit — Automated Verification & Test Table (Part E.iii)",
        "",
        "| # | Module | Input | Expected Answer | Program Output | Status |",
        "| :-: | :--- | :--- | :--- | :--- | :-: |",
    ]
    for r in rows:
        status = "PASS" if r["passed"] else "FAIL"
        md_lines.append(
            f"| {r['id']} | {r['part']} | `{r['input']}` | {r['expected']} | {r['output']} | **{status}** |"
        )

    md_lines.extend([
        "",
        "## Part C — Newton's Law of Cooling Maximum Error Table",
        "",
        f"- **ODE:** `{dyn_res.ode_formulation}`",
        f"- **Analytical Solution:** `{dyn_res.analytical_formula}`",
        f"- **{dyn_res.target_label}:** `{dyn_res.target_value:.4f} {dyn_res.target_unit}`",
        "",
        "| Method | Step Size h (min) | Final Value T(30) (°C) | Maximum Absolute Error (°C) | Time of Max Error (min) |",
        "| :--- | :-: | :-: | :-: | :-: |",
    ])
    for run in dyn_res.runs:
        md_lines.append(
            f"| {run.method_name} | {run.step_size:g} | {run.final_value:.6f} | {run.max_error:.4e} | {run.max_error_time:g} |"
        )

    table_path = output_root / "test_table.md"
    table_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "graphs": saved_graphs,
        "test_table_path": table_path.as_posix(),
        "passed": passed_count,
        "total": len(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    summary = generate_all_outputs()
    print(f"Generated {len(summary['graphs'])} graphs:")
    for g in summary["graphs"]:
        print(f"  - {g}")
    print(f"Test table written to {summary['test_table_path']} ({summary['passed']}/{summary['total']} passed).")
