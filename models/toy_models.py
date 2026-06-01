from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# A FeatureUnion runs several TRANSFORMERS in parallel. Each branch sees the
# same input X and emits some columns; FeatureUnion concatenates them side by
# side into one wider matrix. (Members must have .transform() — estimators like
# LinearRegression/MLPRegressor do NOT belong here; combining model *predictions*
# is stacking, not a FeatureUnion.)
features = FeatureUnion(
    [
        ("scaled", StandardScaler()),  # 3 lag cols -> 3 scaled cols
        # degree-2 interactions of the lags -> 9 cols (no bias term)
        ("interactions", PolynomialFeatures(degree=2, include_bias=False)),
    ]
)

# The union's 12 combined columns feed ONE downstream model.
ToyPipeline = Pipeline(
    [
        ("features", features),  # parallel transforms, concatenated
        ("reg", LinearRegression()),
    ]
)
