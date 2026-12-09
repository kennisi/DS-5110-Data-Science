"""Random Forest configuration. All preprocessing sits inside the pipeline, so it is
fitted on the training fold only."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import tree_common as tc

OUT = tc.RESULTS / "random_forest"
N_ESTIMATORS = 500       # validation error was stable at this size
RARE_MIN_FREQ = 10       # categories seen fewer than 10 times in a training fold are merged
GRID = {"max_features": [0.2, 0.33, 0.5, 1.0],   # share of (one-hot) columns tried at each split
        "min_samples_leaf": [1, 3, 5]}
TARGETS = ["raw", "log"]
FEATURE_SETS = ["base", "time"]


def make_model(nums, cats, max_features, min_samples_leaf, seed=tc.SEED):
    pre = ColumnTransformer([
        # Numeric: training-fold median plus a missing-value indicator.
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        # Categorical: missing as its own level, one-hot, rare levels merged.
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=RARE_MIN_FREQ, sparse_output=False)),
        ]), cats),
    ])
    rf = RandomForestRegressor(n_estimators=N_ESTIMATORS, max_features=max_features,
                               min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=seed)
    return Pipeline([("pre", pre), ("rf", rf)])
