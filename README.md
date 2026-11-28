# Quantitative Finance & Financial Engineering Projects

A collection of projects in derivatives pricing, algorithmic trading, electricity-price modelling, financial econometrics and fund data collection. The repository brings together C++ implementations, Python scripts, Jupyter notebooks, Excel workbooks and project reports.

## Selected projects

| Project | What to look for | Start here |
| --- | --- | --- |
| **C++ PDE option pricing** | Finite-difference grids, backward time stepping and analytical Black–Scholes pricing | [C++ example](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/main.cpp) · [PDE solver](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/pricer.cpp) |
| **Monte Carlo option pricing** | European and Bermudan basket options, variance reduction and regression-based early exercise | [Project report](Quant%20Finance/Pricers/Pricing_Berm_MC/Numerical_Finance.pdf) · [Pricing functions](Quant%20Finance/Pricers/Pricing_Berm_MC/Main.py) |
| **Electricity-price modelling** | Prediction of 24-hour electricity futures, feature engineering and model selection | [Research notebook](Quant%20Finance/QRT_electricity_prices_challenge.ipynb) |
| **Cryptocurrency trading research** | Order-book data, price and volume signals, strategy experiments and fee-aware backtesting | [Project report](Quant%20Finance/Trading_Algo_VWMA/Final_project.pdf) · [Strategy notebook](Quant%20Finance/Trading_Algo_VWMA/Trading_strategies.ipynb) |
| **Financial econometrics** | Factor models, portfolio replication, ARIMA/GARCH and CDS forecasting | [Factor analysis](Quant%20Finance/Factor_analysis_econometrics.py) · [Time series notebooks](TSA) |

## Derivatives pricing

### C++ finite-difference pricer

The implementation constructs time and log-price grids, applies terminal and boundary conditions, and solves backwards through time using matrix operations. The Black–Scholes module also contains analytical European call and put pricing formulas.

- [Example entry point](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/main.cpp)
- [Finite-difference implementation](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/pricer.cpp) and [interface](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/pricer.hpp)
- [Black–Scholes pricing and boundary conditions](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/blackscholes.cpp)
- [Matrix implementation](Quant%20Finance/Pricers/PDE%20pricer%20C%2B%2B/matrix.cpp)

### Monte Carlo pricing and early exercise

The Python implementation includes European single-asset and basket call pricing, pseudo-random and Halton quasi-random sampling, antithetic paths and control variates. The least-squares module estimates continuation values by regression to determine early exercise decisions for basket options.

- [Numerical finance report](Quant%20Finance/Pricers/Pricing_Berm_MC/Numerical_Finance.pdf)
- [Pricing entry points and method comparisons](Quant%20Finance/Pricers/Pricing_Berm_MC/Main.py)
- [Simulation, least-squares exercise and analytical Black–Scholes pricing](Quant%20Finance/Pricers/Pricing_Berm_MC/MonteCarlo.py)
- [Stochastic process module](Quant%20Finance/Pricers/Pricing_Berm_MC/New_SDE.py) · [Payoff module](Quant%20Finance/Pricers/Pricing_Berm_MC/Payoffs.py)
- [Halton sequences](Quant%20Finance/Pricers/Pricing_Berm_MC/Halton_Sequence.py) · [Variance reduction](Quant%20Finance/Pricers/Pricing_Berm_MC/Variance_Reduction.py)

## Trading and market data research

### Cryptocurrency trading strategies

This project studies cryptocurrency order-book snapshots across exchanges. The notebooks reconstruct estimates of traded prices and volumes, investigate price-based, sentiment-based and order-book-based strategies, and incorporate exchange fees in backtesting.

| Component | Source |
| --- | --- |
| Project report | [Final report (PDF)](Quant%20Finance/Trading_Algo_VWMA/Final_project.pdf) |
| Strategy research | [Price, sentiment and order-book strategies](Quant%20Finance/Trading_Algo_VWMA/Trading_strategies.ipynb) |
| Volume-weighted analysis | [VWMA notebook](Quant%20Finance/Trading_Algo_VWMA/vwma_model.ipynb) |
| Backtesting and exchange fees | [Backtest](Quant%20Finance/Trading_Algo_VWMA/backtest.ipynb) · [Fee script](Quant%20Finance/Trading_Algo_VWMA/fees.py) |
| Order-book exploration | [Statistics notebook](Quant%20Finance/Trading_Algo_VWMA/order_books_stats.ipynb) · [Animated order-book visualisation](Quant%20Finance/Trading_Algo_VWMA/animated_order_book.py) · [Data viewer](Quant%20Finance/Trading_Algo_VWMA/data_viewer.ipynb) |
| Text modelling | [Tweet vectorisation and logistic regression](Quant%20Finance/Trading_Algo_VWMA/model_tweets.ipynb) · [Tweet notebook](Quant%20Finance/Trading_Algo_VWMA/tweets.ipynb) |

### Electricity futures price prediction

The [electricity-price challenge notebook](Quant%20Finance/QRT_electricity_prices_challenge.ipynb) explores the prediction of short-term (24-hour) electricity futures prices. Its workflow includes missing-data handling, outlier treatment, energy and weather feature construction, correlation analysis, collinearity checks and regression-based feature selection (including Lasso).

## Statistics and econometrics

| Project | Methods visible in the source | Source |
| --- | --- | --- |
| Factor analysis | PCA, Bai–Ng information criteria, Lasso, factor portfolio replication, rolling OLS and two-sample KS testing | [Python implementation](Quant%20Finance/Factor_analysis_econometrics.py) |
| PCA from scratch | Notebook listed under its original project title | [Notebook](Quant%20Finance/PCA_from_scratch.ipynb) |
| Stock return forecasting | ARMA model selection, residual diagnostics, GARCH and alternative forecasting windows | [Notebook](TSA/ARIMA_stock_analysis.ipynb) |
| CDS return forecasting | Unit-root testing, ARIMAX and ARDL with exogenous variables, forecast comparison and RMSE | [Notebook](TSA/ARDL_ARIMAX_CDS_analysis.ipynb) |

## Additional projects

### Fund data collection and API

The Python scraper uses requests and BeautifulSoup to collect fund information and construct a pandas DataFrame. The Flask/Flask-RESTful implementation exposes fund resources and routes for filtering by risk, performance and manager.

[Web scraping](Webscrapping%26API%20project/Webscrapping.py) · [API implementation](Webscrapping%26API%20project/API_construction.py) · [HTML](Webscrapping%26API%20project/code_html.html) · [CSS](Webscrapping%26API%20project/style.css)

### Excel strategies

- [Carry trade strategy workbook](XL_strategies/Carry_Trade_Strategy.xlsm)
- [Derivatives strategies and analysis workbook](XL_strategies/Derivatives_strategies%26analysis.xlsm)

## Work in progress

The original [work-in-progress directory](zzz-on-going-projects) contains notebooks for a [pricing library](zzz-on-going-projects/lib%20pricing%20from%20scratch/debut%20du%20debut.ipynb) and [option classes and portfolios](zzz-on-going-projects/option_class%26portfolio.ipynb). These are kept separate from the selected projects above.

## Reading and reproducing the projects

- The linked reports, notebooks and source files are the original project materials.
- Some notebooks refer to datasets or machine-specific paths that are not included here. For example, the electricity notebook loads local training/test CSV files, the trading notebooks refer to Tardis order-book snapshots and a fee CSV, and the CDS notebook references a local Excel workbook.
- The portfolio is a collection of separate projects rather than a single installable package. The links above are intended as reading entry points, not a guarantee of standalone execution.

## Supporting documents

[CV (repository copy)](Ahmed_EL_AARADI.pdf) · [Certificates](certificates)
