import datetime
from models.toy_models import ToyModels

import polars as pl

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


def rolling_forecast(df: pl.DataFrame) -> pl.DataFrame:
    Y = df.select(target_col).to_numpy().ravel()
    X = df.select(feature_cols).to_numpy()
    dts = df.select("datetime").to_numpy().ravel()

    Y_TRAIN = Y[:-24]
    X_TRAIN = X[:-24]
    Y_TEST = Y[-24:]
    X_TEST = X[-24:]
    dts_out = dts[-24:]

    # Forward-looking windows shrink at the end of the data, leaving too few
    # (or zero) training rows. Skip any window that lacks a full `window` days
    # of history by returning an empty frame, which map_groups concatenates away.
    if Y_TRAIN.shape[0] < window * 24:
        return pl.DataFrame(schema=FORECAST_SCHEMA)

    model = ToyModels.fit(X_TRAIN, Y_TRAIN)
    yhat = model.transform(X_TEST)
    return pl.DataFrame(
        {
            "datetime": dts_out,
            "linear_regression": yhat[:, 1],
            "nn_regression": yhat[:, 0],
            "holt_winters": yhat[:, 2],
            "price": Y_TEST,
        },
        schema=FORECAST_SCHEMA,
    )


# --- pipeline config ---
# NB: load_real is the *realized* load, which is unknown at day-ahead forecast
# time, so it is excluded to avoid leakage. load_da (the day-ahead forecast) is
# known and kept.

target_col = "price"
window = 56  # days of history used to fit each model (+1 day held out as test)
startdate = datetime.date(2024, 5, 13)
ndays = 7

results = (
    df.group_by_dynamic(
        index_column="datetime",
        every="1d",  # step: start a new window every 1 day
        period=f"{window + 1}d",  # window length: `window` train days + 1 test day
        label="right",
    )
    .map_groups(rolling_forecast, schema=FORECAST_SCHEMA)
    .filter(pl.col("datetime").dt.date() >= startdate)
    .head(24 * ndays * len(feature_cols))
)

print(results)
