import datetime
import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sktime.split import SlidingWindowSplitter  # ExpandingWindowSplitter to grow train

from models.toy_models import ToyModels

# MLPRegressor and Holt-Winters don't converge on these short windows; the
# warnings are expected and would otherwise flood every fold.
warnings.filterwarnings("ignore")

feature_cols = ["price_lag1d", "price_lag2d", "price_lag1w"]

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
    .with_columns(
        pl.col("price").shift(24).alias("price_lag1d"),
        pl.col("price").shift(48).alias("price_lag2d"),
        pl.col("price").shift(168).alias("price_lag1w"),
    )
    .drop_nulls()
    .sort("datetime")
)


FORECAST_SCHEMA = {
    "datetime": pl.Datetime,
    "price": pl.Float64,
    "linear_regression": pl.Float64,
    "nn_regression": pl.Float64,
    "holt_winters": pl.Float64,
}

# --- pipeline config ---
target_col = "price"
window = 56  # days of history used to fit each model (+1 day held out as test)
startdate = datetime.date(2024, 5, 13)
ndays = 7

HOURS = 24


def sktime_backtest(df: pl.DataFrame) -> pl.DataFrame:
    """Rolling 56-day train / 1-day test backtest using sktime's splitter.

    Equivalent to the polars `group_by_dynamic` version in app.py, but the
    windowing is driven by sktime's SlidingWindowSplitter, which yields
    positional integer index arrays (like an sklearn cross-validator).

    Only the slice needed to produce `ndays` test days from `startdate` is fed
    to the splitter (train window + ndays), so it fits ~ndays folds instead of
    one per day across the whole series.
    """
    df = df.sort("datetime")

    # Keep just (window days of history) + (ndays test days). Without this the
    # splitter would fit a model for every day in the full series.
    bt_start = startdate - datetime.timedelta(days=window)
    bt_end = startdate + datetime.timedelta(days=ndays)
    df = df.filter(
        (pl.col("datetime").dt.date() >= bt_start)
        & (pl.col("datetime").dt.date() < bt_end)
    )
    X = df.select(feature_cols).to_numpy()
    Y = df.select(target_col).to_numpy().ravel()
    dts = df.select("datetime").to_numpy().ravel()

    cv = SlidingWindowSplitter(
        window_length=window * HOURS,  # 56-day rolling train window
        fh=np.arange(1, HOURS + 1),  # predict the next 24 hours
        step_length=HOURS,  # advance one day per fold
    )

    # Splitters walk a pandas index; integer positions map back into X/Y.
    y_index = pd.Series(Y, index=pd.RangeIndex(len(Y)))

    frames = []
    for train_idx, test_idx in cv.split(y_index):
        model = clone(ToyModels)  # fresh model each fold (no cross-fold state)
        model.fit(X[train_idx], Y[train_idx])
        yhat = model.transform(X[test_idx])  # (24, 3): columns [nn, linear, hw]
        frames.append(
            pl.DataFrame(
                {
                    "datetime": dts[test_idx],
                    "linear_regression": yhat[:, 1],
                    "nn_regression": yhat[:, 0],
                    "holt_winters": yhat[:, 2],
                    "price": Y[test_idx],
                },
                schema=FORECAST_SCHEMA,
            )
        )

    return pl.concat(frames) if frames else pl.DataFrame(schema=FORECAST_SCHEMA)


if __name__ == "__main__":
    results = (
        sktime_backtest(df)
        .filter(pl.col("datetime").dt.date() >= startdate)
        .head(24 * ndays * len(feature_cols))
    )
    print(results)
