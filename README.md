# ODE Solver Toolkit (GSU 07312)

A menu-driven Python desktop application (built with **Kivy**, **SymPy**, **NumPy**, **SciPy**, and **Matplotlib**) developed for **Differential Equations (GSU 07312)** at Arusha Technical College. It solves, verifies, and plots first-order ODEs, second-order constant-coefficient ODEs, practical dynamics problems (with custom Euler and RK4 solvers), and Laplace transform initial value problems.

---

## Features by Assignment Part

- **Part A — First-Order ODE Solver (`first_order`):**
  - Classifies and solves **Separable**, **First-Order Linear** (integrating factor), and **Bernoulli** equations, including equations with non-unit leading coefficients on `dy/dx`.
  - Supports initial conditions `y(x0) = y0` across all three methods, displays **both the general solution and the particular solution**, renders step-by-step LaTeX equations, verifies by substitution (including the initial condition), and exports labelled plots.
- **Part B — Second-Order ODE Solver (`second_order`):**
  - Solves constant-coefficient linear equations $a y'' + b y' + c y = f(x)$ with optional initial conditions $y(x_0), y'(x_0)$.
  - Forms the characteristic equation $a r^2 + b r + c = 0$, computes discriminant $\Delta = b^2 - 4ac$ and roots, identifies **Distinct Real**, **Repeated Real**, or **Complex Conjugate** cases, computes particular integrals for non-homogeneous $f(x)$, verifies by substitution (cross-checked with `sympy.dsolve`), and plots solutions.
- **Part C — Practical Dynamics & Numerical Solver (`numerical`):**
  - Featured default model: **Newton's Law of Cooling** ($T(0)=90\,^\circ\text{C}$, $T_{\text{env}}=25\,^\circ\text{C}$, $T(10)=60\,^\circ\text{C}$, target $T(30) \approx 35.15\,^\circ\text{C}$), with **Rate of Mixtures**, **Population Dynamics**, and **Mechanical Vibration** also selectable and editable.
  - Implements **custom from-scratch Euler and 4th-order Runge-Kutta (RK4)** functions in `engine/numerical_methods.py` (with `scipy.integrate.solve_ivp` used strictly as an independent verification check).
  - Compares two user-chosen step sizes ($h_1, h_2$), plots analytical, Euler, and RK4 solutions on one labelled graph, tabulates maximum absolute errors, and states the accuracy explanation and real-world meaning.
- **Part D — Laplace Transform IVP Solver (`laplace`):**
  - Preloaded with $y'' + 3y' + 2y = 2$, $y(0) = 0$, $y'(0) = 0$ (and editable for unseen demo IVPs).
  - Displays the transformed $s$-domain equation, $Y(s)$, partial fraction decomposition, inverse Laplace solution $y(t)$, direct substitution verification, long-term behaviour ($\lim_{t \to \infty} y(t)$), and labelled plot over $0 \le t \le 6$.
- **Part E — Menu-Driven Design, Validation, Testing & Documentation:**
  - Multi-screen Kivy GUI with a central Main Menu, strict numeric/expression input validation with clear error messages, automated `pytest` suite, and one-click graph & test-table export.

---

## Project Structure

```text
.
├── main.py                        # Main entry point (launches the Kivy GUI)
├── pytest.ini                     # Pytest configuration (sets pythonpath = .)
├── requirements.txt               # Python dependencies
├── README.md                      # Installation, usage, and test documentation
├── app/
│   ├── app.py                     # ODESolverToolkitApp (ScreenManager with 5 screens)
│   └── screens/
│       ├── base_screen.py         # Shared header, cards, scroll labels, PNG texture loader
│       ├── menu_screen.py         # Main menu selecting Parts A–D
│       ├── home_screen.py         # Part A: First-Order ODE screen
│       ├── second_order_screen.py # Part B: Second-Order ODE screen
│       ├── numerical_screen.py    # Part C: Dynamics & Euler/RK4 screen
│       └── laplace_screen.py      # Part D: Laplace Transform screen
├── engine/
│   ├── parser.py                  # Restricted AST mathematical expression & IC parser
│   ├── classifier.py              # First-order ODE classifier (separable/linear/Bernoulli)
│   ├── method_registry.py         # Applicable solving method registry
│   ├── separable_solver.py        # Part A: Separable ODE & IVP solver
│   ├── linear_solver.py           # Part A: Linear integrating-factor solver
│   ├── bernoulli_solver.py        # Part A: Bernoulli substitution solver
│   ├── second_order_solver.py     # Part B: Constant-coefficient 2nd-order solver
│   ├── numerical_methods.py       # Part C: Custom Euler & RK4 implementations
│   ├── dynamics_models.py         # Part C: Cooling, Mixtures, Population, Vibration models
│   ├── laplace_solver.py          # Part D: Laplace transform & partial-fractions solver
│   ├── verifier.py                # Direct substitution & IC verifier (1st & 2nd order)
│   ├── math_renderer.py           # LaTeX MathText renderer for Kivy
│   ├── step_generator.py          # Step preparation helper
│   └── plotter.py                 # Labelled Matplotlib graph generator (Agg PNG + 300 DPI save)
├── models/
│   ├── solution_step.py           # SolutionStep model
│   └── solver_results.py          # Structured result dataclasses for Parts A–D
├── scripts/
│   └── generate_outputs.py        # Exports 300-DPI report graphs & outputs/test_table.md
└── tests/                         # Automated pytest suite covering Parts A–E
```

---

## Installation (Windows PowerShell)

1. Navigate to the project folder:
   ```powershell
   cd <path-to-project>
   ```
2. (Recommended) Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## How to Run the Application

Start the menu-driven desktop GUI from the project root:

```powershell
python main.py
```

### Using the Main Menu
1. **Part A — First-Order ODE Solver:** Enter an equation (e.g., `dy/dx = 2*x*y` or `dy/dx + 2*y = exp(x)`) and optional initial condition (e.g., `y(0)=1`), then click **Solve**. Use **Previous Step / Next Step** to step through the rendered LaTeX derivation, **Method** to switch methods when multiple apply, and **Save Graph** to export a plot.
2. **Part B — Second-Order ODE Solver:** Enter numeric coefficients `a`, `b`, `c`, forcing function `f(x)`, and optional initial conditions `x0`, `y(x0)`, `y'(x0)`, then click **Solve** (or click any preset button).
3. **Part C — Practical Dynamics & Numerical Solver:** Opens with **Newton's Law of Cooling** preloaded. Edit any parameter or step sizes `h1`, `h2` (or switch to Rate of Mixtures, Population Dynamics, or Mechanical Vibration) and click **Solve & Compare (Euler + RK4)**. Click **Save Graph PNG** to save a 300-DPI labelled graph.
4. **Part D — Laplace Transform IVP Solver:** Opens with `y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0` solved and plotted on `0 <= t <= 6`. Edit coefficients, `f(t)`, initial conditions, or `t_max` to test any unseen equation.

---

## Exporting Report Graphs & Test Table

To export all 300-DPI labelled PNG graphs (`outputs/graphs/`) and regenerate the verification test table (`outputs/test_table.md`) from the command line:

```powershell
python -m scripts.generate_outputs
```

*(You can also trigger this from the **Export Report Graphs & Test Table** button at the bottom of the Main Menu.)*

---

## Running Automated Tests

Run the full test suite from the project root:

```powershell
pytest
```

### Summary Test Table (Part E.iii)

| # | Module | Input | Expected Answer | Status |
| :-: | :--- | :--- | :--- | :-: |
| 1 | Part A (Separable IVP) | `dy/dx = 2*x*y; y(0) = 3` | General: `y = C*exp(x^2)`; Particular: `y = 3*exp(x^2)` | Verified by `pytest` |
| 2 | Part A (Linear IVP) | `dy/dx + 2*y = exp(x); y(0) = 1` | `y(x) = exp(x)/3 + (2/3)*exp(-2*x)` | Verified by `pytest` |
| 3 | Part B (Distinct Real) | `y'' - 3y' + 2y = 0; y(0)=1, y'(0)=0` | Roots `2, 1`; `y(x) = 2*exp(x) - exp(2*x)` | Verified by `pytest` |
| 4 | Part B (Repeated Root) | `y'' + 4y' + 4y = 0` | Repeated root `-2`; `y(x) = (C1 + C2*x)*exp(-2*x)` | Verified by `pytest` |
| 5 | Part B (Complex Roots) | `y'' + 2y' + 5y = 0; y(0)=1, y'(0)=0` | Roots `-1 +/- 2i`; `y(x) = exp(-x)*(cos(2x) + 0.5*sin(2x))` | Verified by `pytest` |
| 6 | Part C (Newton's Cooling) | `T(0)=90, T_env=25, T(10)=60, t=30; h1=2, h2=0.5` | `T(30) = 35.1479 deg C`; RK4 error << Euler error | Verified by `pytest` |
| 7 | Part D (Laplace IVP) | `y'' + 3y' + 2y = 2; y(0)=0, y'(0)=0` | `Y(s)=1/s - 2/(s+1) + 1/(s+2)`; `y(t)=1 - 2e^(-t) + e^(-2t)`; limit `1` | Verified by `pytest` |
| 8 | Part E (Validation) | Second-order `a = 'abc', b = 3, c = 2` | Rejected cleanly with clear numeric validation error | Verified by `pytest` |

See `outputs/test_table.md` for exact recorded program outputs and the Part C maximum error table.
