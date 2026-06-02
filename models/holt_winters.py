import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from statsmodels.tsa.holtwinters import ExponentialSmoothing


class HoltWintersRegressor(RegressorMixin, BaseEstimator):
    """Holt-Winters exponential smoothing wrapped in the sklearn estimator API.

    This is a *univariate* time-series model: it forecasts from the target
    series `y` itself and ignores the feature matrix `X`. It still conforms to
    fit(X, y) / predict(X) so it can drop into Pipeline, VotingRegressor, etc.
    `y` must be in time order (app.py sorts by datetime), and predict returns
    one out-of-sample forecast per row of `X`.

    The level/trend/season recursions, parameter optimization (alpha/beta/gamma)
    and initialization are all handled by statsmodels' ExponentialSmoothing.
    """

    def __init__(self, seasonal_periods=24, trend="add", seasonal="add", damped_trend=False):
        # store-as-is, names match args (required by BaseEstimator.get_params)
        self.seasonal_periods = seasonal_periods
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend

    def fit(self, X, y):
        obs = np.asarray(y, dtype=np.float64).ravel()
        self.result_ = ExponentialSmoothing(
            obs,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
            damped_trend=self.damped_trend,
            initialization_method="estimated",
        ).fit()
        return self  # required by the sklearn API

    def predict(self, X):
        # out-of-sample: one forecast per row of X, starting after the train series
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        return np.asarray(self.result_.forecast(n))
