# Monte Carlo derivatives pricing

[Portfolio](../../../README.md) · [Numerical finance report (PDF)](Numerical_Finance.pdf) · [Pricing entry points](Main.py)

Python implementations of European option pricing and least-squares early exercise for Bermudan basket options.

## Methods

- Single-asset and multi-asset Black–Scholes Euler simulation.
- Pseudo-random and Halton quasi-random sampling.
- Antithetic paths and control variates, including combinations.
- Least-squares regression on in-the-money paths to estimate continuation values at exercise dates.
- Analytical European call and put pricing as a reference.

## Source map

| File | Role |
| --- | --- |
| [Main.py](Main.py) | European single-asset and basket pricing, Bermudan pricing and method comparisons |
| [MonteCarlo.py](MonteCarlo.py) | Simulation, least-squares exercise and analytical Black–Scholes |
| [New_SDE.py](New_SDE.py) | Stochastic processes and Euler path generation |
| [Payoffs.py](Payoffs.py) | Payoff definitions |
| [Halton_Sequence.py](Halton_Sequence.py) | Quasi-random sequences |
| [Variance_Reduction.py](Variance_Reduction.py) | Antithetic paths and variance reduction |
| [ContinuousGenerator.py](ContinuousGenerator.py) · [DiscreteGenerator.py](DiscreteGenerator.py) · [UniformGenerator.py](UniformGenerator.py) | Random-generation modules |
| [Matrix_decomp.py](Matrix_decomp.py) | Matrix operations and decomposition |

## Reading and execution

Start with the report, then inspect the functions `MC_EU_Price_1D`, `MC_EU_Price` and `LS_BMD_Price` in Main.py. The source imports NumPy and Matplotlib, among standard-library and local modules. Run from this directory if experimenting with the original scripts; dependency versions and successful execution have not been independently verified.
