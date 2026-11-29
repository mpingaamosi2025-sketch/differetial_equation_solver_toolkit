# Differential Equation Tutor

An offline desktop application built with Python, Kivy, and SymPy that helps students solve first-order separable, linear, and Bernoulli differential equations step by step, with detailed mathematical explanations and solution verification.

## Main Features
- **Step-by-Step Derivation**: Generates a complete mathematical solution process with educational explanations and reasons for each operation.
- **Robust Mathematical Engine**: Parses differential equations safely, detects separable equations, separates variables, integrates symbolically, applies integration constants, rearranges to general solutions, and verifies solutions.
- **First-Order Linear Solver**: Automatically identifies equations of the form dy/dx + P(x)y = Q(x) and solves them with integrating factors.
- **Bernoulli Solver**: Uses v = y**(1-n) to transform Bernoulli equations into linear equations.
- **Restricted Math Parser**: Supports common trigonometric, inverse-trigonometric, exponential, logarithmic, hyperbolic, square-root, and absolute-value functions without evaluating arbitrary Python expressions.
- **Direct Integration**: Solves separable equations whose right-hand side depends only on x, including constants, zero, and integrands such as sin(x) and 1/x.
- **Interactive Kivy GUI**: Modern desktop interface featuring quick example buttons, equation analysis, step navigation, and final verification.
- **Comprehensive Test Suite**: Automated unit tests using `pytest` covering parser, classifier, solver, step generator, and verifier.

## Technology Stack
- **Python 3**
- **Kivy** (Graphical User Interface)
- **SymPy** (Symbolic Mathematics)
- **NumPy & SciPy** (Numerical computations)
- **Matplotlib** (Visualization support)
- **Pytest** (Automated testing)

## Project Structure
```
differential_equation_tutor/
│
├── main.py
├── requirements.txt
├── README.md
│
├── app/
│   ├── __init__.py
│   ├── app.py
│   └── screens/
│       ├── __init__.py
│       └── home_screen.py
│
├── engine/
│   ├── __init__.py
│   ├── parser.py
│   ├── classifier.py
│   ├── separable_solver.py
│   ├── linear_solver.py
│   ├── bernoulli_solver.py
│   ├── method_registry.py
│   ├── step_generator.py
│   └── verifier.py
│
├── models/
│   ├── __init__.py
│   └── solution_step.py
│
├── tests/
│   ├── test_parser.py
│   ├── test_classifier.py
│   ├── test_separable_solver.py
│   ├── test_linear_solver.py
│   ├── test_bernoulli_solver.py
│   ├── test_step_generator.py
│   └── test_verifier.py
│
└── assets/
    └── icons/
```

## Installation Instructions (Windows PowerShell)

1. Open PowerShell and navigate to your project directory:
   ```powershell
   cd C:\Projects\differential_equation_tutor
   ```

2. Create a Python virtual environment:
   ```powershell
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   *(If prompted about script execution policy, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` first)*

4. Upgrade pip and install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## How to Run the Application

Run the main application entry point:
```python
python main.py
```
Or with the virtual environment activated:
```powershell
python main.py
```

## Running Automated Tests

Run pytest to execute all automated unit tests:
```powershell
pytest
```

## Supported Equation Types
- **First-Order Separable Ordinary Differential Equations (ODEs)** of the form $dy/dx = f(x)g(y)$ or general implicit separable forms.
- **First-Order Linear Ordinary Differential Equations (ODEs)** of the form $dy/dx + P(x)y = Q(x)$, solved using the integrating-factor method.
- **Bernoulli Ordinary Differential Equations** of the form $dy/dx + P(x)y = Q(x)y^n$, with $n \ne 0,1$, solved using $v=y^{1-n}$.
- **First-order ODEs with separable right-hand sides** $dy/dx=f(x)g(y)$, including x-only, y-only, constant, and zero right-hand sides.

### Mathematical Input Syntax

Use explicit function-call notation such as `sin(x)`, `sqrt(x)`, `log(x)`, and `sinh(x)`. Supported functions include `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `exp`, `log`/`ln`, `sqrt`, `sinh`, `cosh`, `tanh`, and `abs`. The constants `pi`, `E`/`e`, and the integration constant `C` are recognized. Absolute values may also be entered as `|x|`.

Implicit multiplication is accepted where unambiguous (for example, `2x` and `2(x+1)`). Function shorthand such as `sinx` is intentionally rejected; enter `sin(x)` instead.

### Linear Equation Examples

```text
dy/dx + 2*y = exp(x)
dy/dx + 3*y = 6
dy/dx - 2*y = x
dy/dx + x*y = x
dy/dx + 2*x*y = x
```

Initial-value problems can be entered in a single line using a semicolon:

```text
dy/dx + 2*y = exp(x); y(0)=1
```

### Bernoulli Equation Examples

```text
dy/dx + y = x*y**2
dy/dx + 2*y = y**2
dy/dx + x*y = x*y**3
dy/dx - y = x*y**2
dy/dx + 3*y = x*y**(1/2)
```

## Example Equations
1. `dy/dx = 2*x*y`
2. `dy/dx = x/y`
3. `dy/dx = 3*x**2*y`
4. `dy/dx = y`
5. `dy/dx = x*(1+y**2)`

## Current Limitations
- Supports first-order separable, linear, and Bernoulli equations.
- Other first-order equations are reported as unsupported unless an implemented method applies.
- Function calls must use parentheses; ambiguous shorthand such as `sinx` is rejected with a syntax hint.
- The parser does not accept arbitrary Python identifiers, attribute access, imports, or function calls.
- Bernoulli exponents must be a fixed numeric exponent other than 0 or 1.
- Fractional exponents require a real-domain branch; lost solutions at y=0 are reported for positive exponents.
- Higher-order equations, exact equations, and homogeneous equations are not yet supported.
- Initial-value support accepts `y(a)=b` conditions separated from the equation by a semicolon or comma.
- Equations with both linear and separable classifications use the separable method in automatic mode to preserve existing behavior.

## Future Development Roadmap
- Homogeneous equations.
- Exact differential equations.
- Second-order linear differential equations.
- Laplace transforms & numerical ODE solvers.
