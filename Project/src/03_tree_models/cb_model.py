"""CatBoost configuration. Categorical predictors and missing values use CatBoost's
native handling."""
from catboost import CatBoostRegressor, Pool

import tree_common as tc

OUT = tc.RESULTS / "catboost"
LEARNING_RATE = 0.1      # fixed to keep the tuning time manageable on a laptop CPU
MAX_ITER = 5000          # upper bound; early stopping sets the actual number
OD_WAIT = 150            # stop after 150 rounds without improvement
INNER_FRAC = 0.15        # share of training-fold listings held out for early stopping
STAGE_A = {"depth": 6, "l2_leaf_reg": 3.0}               # stage A: compare target and features
GRID_B = {"depth": [4, 6, 8], "l2_leaf_reg": [1.0, 3.0, 10.0]}   # stage B: tree structure
TARGETS = ["raw", "log"]
FEATURE_SETS = ["base", "time"]


def prepare_X(frame, nums, cats):
    """CatBoost needs categorical columns as strings without NaN; numeric NaN is kept."""
    X = frame[nums + cats].copy()
    X[cats] = X[cats].fillna("missing").astype(str)
    return X


def make_model(depth, l2_leaf_reg, iterations=MAX_ITER, early_stop=True, seed=tc.SEED):
    params = dict(loss_function="RMSE", iterations=iterations, learning_rate=LEARNING_RATE,
                  depth=depth, l2_leaf_reg=l2_leaf_reg, random_seed=seed, thread_count=-1,
                  allow_writing_files=False, verbose=0)
    if early_stop:
        params.update(od_type="Iter", od_wait=OD_WAIT, use_best_model=True)
    return CatBoostRegressor(**params)


def fit_with_inner_es(X_tr, y_tr, listing_ids, cats, depth, l2, seed):
    """Fit with early stopping on listings held out from the training fold.
    Returns the model and the number of trees kept."""
    i_fit, i_es = tc.inner_split(listing_ids.reset_index(drop=True), INNER_FRAC, seed)
    m = make_model(depth, l2, seed=seed)
    m.fit(Pool(X_tr.iloc[i_fit], y_tr[i_fit], cat_features=cats),
          eval_set=Pool(X_tr.iloc[i_es], y_tr[i_es], cat_features=cats))
    return m, int(m.get_best_iteration()) + 1
