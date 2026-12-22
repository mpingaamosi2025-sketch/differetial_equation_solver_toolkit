# ODE Solver Toolkit — Automated Verification & Test Table (Part E.iii)

| # | Module | Input | Expected Answer | Program Output | Status |
| :-: | :--- | :--- | :--- | :--- | :-: |
| 1 | Part A (Separable IVP) | `dy/dx = 2*x*y; y(0) = 3` | General: y = C*exp(x^2); Particular: y = 3*exp(x^2) | General: Eq(y(x), C*exp(x**2)); Particular: Eq(y(x), 3*exp(x**2)) | **PASS** |
| 2 | Part A (Linear IVP) | `dy/dx + 2*y = exp(x); y(0) = 1` | y(x) = exp(x)/3 + (2/3)*exp(-2*x) | Eq(y(x), (exp(3*x) + 2)*exp(-2*x)/3) (Verified: True) | **PASS** |
| 3 | Part B (2nd Order Distinct Real) | `y'' - 3y' + 2y = 0; y(0)=1, y'(0)=0` | Roots r=2,1 (Distinct Real); y(x) = 2*exp(x) - exp(2*x) | Distinct Real Roots (Delta > 0); y(x) = (2 - exp(x))*exp(x) | **PASS** |
| 4 | Part B (2nd Order Repeated Root) | `y'' + 4y' + 4y = 0` | Root r=-2 (Repeated); y(x) = (C1 + C2*x)*exp(-2*x) | Repeated Real Root (Delta = 0); y(x) = (C1 + C2*x)*exp(-2*x) | **PASS** |
| 5 | Part B (2nd Order Complex Roots) | `y'' + 2y' + 5y = 0; y(0)=1, y'(0)=0` | Roots -1 +/- 2i; y(x) = exp(-x)*(cos(2x) + 0.5*sin(2x)) | Complex Conjugate Roots (Delta < 0); y(x) = (sin(2*x)/2 + cos(2*x))*exp(-x) | **PASS** |
| 6 | Part C (Newton's Cooling Numerical) | `T(0)=90, T_env=25, T(10)=60, t=30; h1=2.0, h2=0.5` | T(30) = 35.1479 deg C; RK4 error << Euler error | T(30) = 35.1479 deg C; Euler(0.5) err=3.75e-01, RK4(0.5) err=1.88e-07 | **PASS** |
| 7 | Part D (Laplace Transform IVP) | `y'' + 3y' + 2y = 2; y(0)=0, y'(0)=0` | Y(s)=1/s - 2/(s+1) + 1/(s+2); y(t)=1 - 2e^(-t) + e^(-2t); lim=1 | Y(s) = 1/(s + 2) - 2/(s + 1) + 1/s; y(t) = 1 - 2*exp(-t) + exp(-2*t); lim=1 | **PASS** |
| 8 | Part E (Input Validation) | `Second-order ODE with a = 'abc', b = 3, c = 2` | Rejected gracefully with clear numeric validation error | Coefficient a must be a valid number: Unsupported symbol or function 'abc'. | **PASS** |

## Part C — Newton's Law of Cooling Maximum Error Table

- **ODE:** `dT/dt = -k(T - 25),  T(0) = 90 deg C,  T(10) = 60 deg C  =>  k = 0.061904 min^-1`
- **Analytical Solution:** `T(t) = 25 + 65*exp(-0.061904*t)`
- **Temperature at t = 30 min:** `35.1479 deg C`

| Method | Step Size h (min) | Final Value T(30) (°C) | Maximum Absolute Error (°C) | Time of Max Error (min) |
| :--- | :-: | :-: | :-: | :-: |
| Euler | 2 | 33.951664 | 1.5621e+00 | 16 |
| Euler | 0.5 | 34.854436 | 3.7492e-01 | 16 |
| RK4 | 2 | 35.147970 | 5.1914e-05 | 16 |
| RK4 | 0.5 | 35.147929 | 1.8766e-07 | 16 |
