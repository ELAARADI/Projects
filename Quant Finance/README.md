# Quantitative finance research

[Portfolio](../README.md)

## Derivatives pricing

- [C++ finite-difference option pricer](Pricers/PDE%20pricer%20C%2B%2B/README.md)
- [Monte Carlo European and Bermudan pricing](Pricers/Pricing_Berm_MC/README.md)

## Electricity futures price prediction

[Open the QRT electricity-price challenge notebook](QRT_electricity_prices_challenge.ipynb)

The project studies short-term (24-hour) electricity futures price estimation. Its documented workflow includes:

1. Target distribution and missing-data exploration, interpolation and outlier treatment.
2. Energy and weather feature construction.
3. Correlation and linear/nonlinear feature exploration.
4. Collinearity checks and regression-based feature selection, including Lasso.

The notebook references local training features, target and test CSV files that are not included. It contains the research methodology and code; no competition ranking or predictive performance is claimed here.

## Factor analysis and PCA

[Factor analysis implementation](Factor_analysis_econometrics.py) · [PCA from scratch notebook](PCA_from_scratch.ipynb)

The factor analysis script covers PCA, Bai–Ng information criteria, Lasso factor selection, minimum-volatility portfolio construction, factor replication, rolling OLS and two-sample KS testing. The PCA notebook is linked under its original title.

## Trading research

[Cryptocurrency trading and order-book project](Trading_Algo_VWMA/README.md)
