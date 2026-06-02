from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingRegressor
from sklearn.neural_network import MLPRegressor
from models.holt_winters import HoltWintersRegressor

NN_Regressor = Pipeline(
    [
        ("scaled", StandardScaler()),
        ("nn", MLPRegressor()),
    ]
)

# VotingRegressor averages the base models' predictions — no meta-model is
# learned ("combine them all without a model"). Use .transform(X) to get each
# base model's prediction as its own column for further analysis, and
# .predict(X) for the averaged result.
ToyModels = VotingRegressor(
    [
        ("nn", NN_Regressor),
        ("linear", LinearRegression()),
        ("hw", HoltWintersRegressor()),
    ],
)
