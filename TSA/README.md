# Financial time series and econometrics

[Portfolio](../README.md)

## Stock return modelling

[ARIMA_stock_analysis.ipynb](ARIMA_stock_analysis.ipynb)

The notebook investigates ARMA model selection, ACF/PACF diagnostics, normality and unit-root tests, GARCH modelling and fixed, expanding and recursive forecast windows.

![GARCH expanding-window forecast and actual returns](../docs/images/garch-expanding-window.png)

*Original saved output from notebook cell 13 (one-based).*

## CDS return modelling

[ARDL_ARIMAX_CDS_analysis.ipynb](ARDL_ARIMAX_CDS_analysis.ipynb)

The notebook studies CDS returns and exogenous macroeconomic variables using unit-root testing, ARIMAX and ARDL models, with forecast comparisons over a six-observation holdout.

![ARIMAX forecast and original CDS returns](../docs/images/cds-arimax.png)

*Original saved output from notebook cell 11.*

## Reproducibility and interpretation

The CDS notebook references a local Excel workbook not included here. The stock notebook uses external market data. The figures are saved historical notebook outputs, not rerun or independently validated forecasts.

In both notebooks, some cells labelled RMSE actually compute a sum of squared errors without dividing by the observation count or taking a square root. The original analysis is preserved, and those values are not presented here as validated RMSE metrics.
