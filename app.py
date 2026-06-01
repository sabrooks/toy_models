import datetime

import polars as pl
from sklearn.linear_model import LinearRegression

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

# --- pipeline config ---
# NB: load_real is the *realized* load, which is unknown at day-ahead forecast
# time, so it is excluded to avoid leakage. load_da (the day-ahead forecast) is
# known and kept.
feature_cols = ["load_da", "price_lag1d", "price_lag2d", "price_lag1w"]
target_col = "price"
window = 56  # days of history used to fit each per-hour model
startdate = datetime.date(2024, 5, 13)
ndays = 7


def rolling_forecast(df, feature_cols, target_col, window, startdate, ndays):
    """Day-ahead forecast: one LinearRegression per hour, refit each day on the
    previous `window` days of the same hour (the ::24 stride)."""
    X = df.select(feature_cols).to_numpy()
    Y = df.select(target_col).to_numpy().ravel()
    dt = df.get_column("datetime").to_numpy()

    start_idx = (
        df.with_row_index()
        .filter(
            pl.col("datetime")
            == datetime.datetime.combine(startdate, datetime.time(0))
        )
        .get_column("index")[0]
    )

    records = []
    for step in range(ndays * 24):
        i = start_idx + step
        X_window = X[i - window * 24 : i : 24, :]  # same hour, prior `window` days
        Y_window = Y[i - window * 24 : i : 24]

        arx = LinearRegression().fit(X_window, Y_window)
        yhat = arx.predict(X[i, :].reshape(1, -1))[0]
        records.append((dt[i], float(Y[i]), float(yhat)))

    return pl.DataFrame(
        records, schema=["datetime", "price", "forecast"], orient="row"
    )


forecast = rolling_forecast(df, feature_cols, target_col, window, startdate, ndays)
mae = forecast.select((pl.col("price") - pl.col("forecast")).abs().mean()).item()

print(forecast.head(8))
print(f"\nMAE over {ndays} days: {mae:.2f}")
