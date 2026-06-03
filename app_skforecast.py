import datetime
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from skforecast.recursive import ForecasterRecursive
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster

from models.toy_models import NN_Regressor
from models.holt_winters import HoltWintersRegressor

# MLPRegressor and Holt-Winters don't converge on these short windows; the
# warnings are expected and would otherwise flood every fold.
warnings.filterwarnings("ignore")

# --- pipeline config ---
target_col = "price"
window = 56  # days of history used to fit each model
startdate = datetime.date(2024, 5, 13)
ndays = 7

HOURS = 24

# These are exactly lags 24 / 48 / 168 of `price` (1 day / 2 days / 1 week).
# In app.py / app_sktime.py they were materialised as columns via .shift();
# skforecast builds them internally from the target, so we pass the lag numbers
# instead of feature columns. Because every lag is >= the 24h horizon, the
# recursive forecaster never has to feed its own predictions back in — the
# lagged values are all already-observed, so this matches the day-ahead setup.
LAGS = [24, 48, 168]


# Note: no .shift()/lag columns here — skforecast derives the lags itself.
df = (
    pl.read_csv("data/epex.csv")
    .with_columns(
        pl.col("date").cast(pl.String).str.strptime(pl.Date, "%Y%m%d"),
    )
    .with_columns(
        (pl.col("date").cast(pl.Datetime) + pl.duration(hours=pl.col("hour"))).alias(
            "datetime"
        )
    )
    .drop(["date", "hour", "day_of_week"])
    .sort("datetime")
)


FORECAST_SCHEMA = {
    "datetime": pl.Datetime,
    "price": pl.Float64,
    "linear_regression": pl.Float64,
    "nn_regression": pl.Float64,
    "holt_winters": pl.Float64,
}


def to_series(df: pl.DataFrame) -> pd.Series:
    """polars frame -> pandas Series of price with an hourly DatetimeIndex.

    skforecast needs a pandas Series whose index has a known frequency so it can
    extend it when forecasting forward. We set freq='h' explicitly.
    """
    pdf = df.select(["datetime", target_col]).to_pandas()
    s = pd.Series(
        pdf[target_col].to_numpy(),
        index=pd.DatetimeIndex(pdf["datetime"]),
        name=target_col,
    )
    return s.asfreq("h")


def skforecast_backtest(df: pl.DataFrame) -> pl.DataFrame:
    """Rolling 56-day train / 1-day (24h) test backtest using skforecast.

    Equivalent to the polars `group_by_dynamic` version in app.py and the
    sktime `SlidingWindowSplitter` version in app_sktime.py, but here the
    windowing AND the lag-feature construction are both driven by skforecast:

      * TimeSeriesFold replaces the splitter (window_size + steps + fold_stride).
      * ForecasterRecursive builds the [24, 48, 168] lag matrix from the target,
        so the manual .shift() feature columns are gone.

    Holt-Winters is univariate — it forecasts from the target series itself and
    ignores any feature matrix — so it does NOT fit skforecast's regressor
    abstraction (lag-matrix -> next value, applied recursively). We still drive
    it over the *same* folds, mirroring how app_sktime.py reused the splitter.
    """
    df = df.sort("datetime")

    # Keep just (window days of history) + (ndays test days), same slice as the
    # other versions, so we fit ~ndays folds instead of one per day.
    bt_start = startdate - datetime.timedelta(days=window)
    bt_end = startdate + datetime.timedelta(days=ndays)
    df = df.filter(
        (pl.col("datetime").dt.date() >= bt_start)
        & (pl.col("datetime").dt.date() < bt_end)
    )

    y = to_series(df)

    # initial_train_size = window days; first prediction is `startdate`. Sliding
    # (fixed_train_size) + refit reproduces a fresh model on a 56-day window each
    # fold, exactly like clone()/fit() in the other backtests.
    cv = TimeSeriesFold(
        steps=HOURS,                     # predict the next 24 hours
        initial_train_size=window * HOURS,
        fold_stride=HOURS,               # advance one day per fold
        window_size=max(LAGS),           # rows of history a fold needs for its lags
        fixed_train_size=True,           # slide the train window (don't grow it)
        refit=True,                      # re-fit each fold
        verbose=False,
    )

    # --- regressor models: skforecast does the lagging + backtest loop ---
    forecasters = {
        "linear_regression": LinearRegression(),
        "nn_regression": clone(NN_Regressor),
    }
    preds = {}
    for name, regressor in forecasters.items():
        forecaster = ForecasterRecursive(estimator=regressor, lags=LAGS)
        _, p = backtesting_forecaster(
            forecaster=forecaster,
            y=y,
            cv=cv,
            metric="mean_absolute_error",
            verbose=False,
            show_progress=False,
        )
        preds[name] = p["pred"].to_numpy()

    # --- Holt-Winters: univariate, run over the identical folds by hand ---
    hw_pred = np.empty(0)
    hw_dt = []
    for fold in cv.split(X=y, as_pandas=False):
        (train_start, train_end) = fold[1]
        (test_start, test_end) = fold[3]
        model = HoltWintersRegressor().fit(None, y.iloc[train_start:train_end].to_numpy())
        hw_pred = np.concatenate([hw_pred, model.predict(np.empty((test_end - test_start, 1)))])
        hw_dt.extend(y.index[test_start:test_end])

    # predictions from backtesting_forecaster share the same datetime index/order
    out_dt = pd.DatetimeIndex(hw_dt)
    return pl.DataFrame(
        {
            "datetime": out_dt.to_numpy(),
            "linear_regression": preds["linear_regression"],
            "nn_regression": preds["nn_regression"],
            "holt_winters": hw_pred,
            "price": y.reindex(out_dt).to_numpy(),
        },
        schema=FORECAST_SCHEMA,
    )


if __name__ == "__main__":
    results = (
        skforecast_backtest(df)
        .filter(pl.col("datetime").dt.date() >= startdate)
        .head(24 * ndays * len(LAGS))
    )
    print(results)
