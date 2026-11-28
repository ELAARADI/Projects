# C++ PDE option pricing

[Portfolio](../../../README.md) · [Example](main.cpp) · [Solver](pricer.cpp)

A C++ implementation of option pricing using a finite-difference grid in time and log-price, alongside analytical Black–Scholes call and put formulas.

## Implementation

| File | Role |
| --- | --- |
| [main.cpp](main.cpp) | Example parameters and calls to numerical and analytical pricing routines |
| [pricer.cpp](pricer.cpp) · [header](pricer.hpp) | Grid construction, boundary/terminal conditions, matrices and backward time stepping |
| [blackscholes.cpp](blackscholes.cpp) · [header](blackscholes.hpp) | Constant-volatility coefficients, call payoff and analytical pricing |
| [matrix.cpp](matrix.cpp) · [header](matrix.hpp) | Matrix storage, operations and inversion |

The solver builds the time and space grids, initializes the terminal value and computes the earlier values recursively. Its theta parameter is set to 0.5 in the constructor.

## Example

The original example uses spot and strike of 100, maturity of one year, volatility of 20%, rate of 5%, dividend yield of zero, 10 space intervals and 100 time intervals. It prints a numerical value grid and an analytical call price.

To attempt a local build from this directory with a C++ compiler:

```sh
c++ -std=c++17 main.cpp pricer.cpp blackscholes.cpp matrix.cpp -o pde_example
./pde_example
```

This command is a suggested build based on the source layout; it has not been executed as part of this documentation update. The original implementation is retained unchanged, including its numerical assumptions and hard-coded parameters. No numerical agreement, convergence or performance claims are made.
