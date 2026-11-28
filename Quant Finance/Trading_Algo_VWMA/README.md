# Cryptocurrency trading and order-book research

[Portfolio](../../README.md) · [Final project report (PDF)](Final_project.pdf)

Research into trading signals constructed from cryptocurrency order-book snapshots, price and volume estimates, and tweet-based features.

## Volume-weighted moving averages and backtesting

The VWMA and backtest notebooks load exchange snapshots, calculate mid-prices, estimate traded prices and volumes from changes in the book, and explore volume-weighted signals. The backtest notebook also loads a fee schedule and defines fee lookup logic.

![Traded price and VWMA curves](../../docs/images/vwma-price.png)

*Original saved output from [backtest.ipynb](backtest.ipynb), notebook cell 24 (one-based).*

## Strategy research

The strategy notebook contains price-based, sentiment-based and order-book-based experiments, including analysis of return distributions.

![Max to short strategy return distribution](../../docs/images/strategy-return-distribution.png)

*Original saved output from [Trading_strategies.ipynb](Trading_strategies.ipynb), cell 10. The histogram and normal fit are exploratory results, not evidence of live or independently validated profitability.*

## Explore the implementation

| Area | Source |
| --- | --- |
| Strategy construction | [Trading_strategies.ipynb](Trading_strategies.ipynb) |
| VWMA | [vwma_model.ipynb](vwma_model.ipynb) |
| Backtest and fees | [backtest.ipynb](backtest.ipynb) · [fees.py](fees.py) |
| Order-book exploration | [order_books_stats.ipynb](order_books_stats.ipynb) · [animated_order_book.py](animated_order_book.py) · [data_viewer.ipynb](data_viewer.ipynb) |
| Tweet modelling | [model_tweets.ipynb](model_tweets.ipynb) — CountVectorizer and logistic regression · [tweets.ipynb](tweets.ipynb) |

## Data and reproducibility

The original notebooks refer to external Tardis order-book snapshots, local data paths and a fee CSV not present in the repository. The existing tweet CSV is retained. The saved figures can be viewed without downloading those inputs; rerunning the analysis requires the original datasets and dependencies.
