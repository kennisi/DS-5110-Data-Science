"""Random Forest: five-fold grouped cross-validation on the development listings.

Full grid: target (raw, log) x feature set (base, time) x max_features x min_samples_leaf.
Writes results/random_forest/cv/: cv_fold_metrics.csv, cv_summary.csv, best_config.json.
"""
import itertools
import json
import time

import numpy as np
import pandas as pd

import tree_common as tc
from rf_model import FEATURE_SETS, GRID, OUT, TARGETS, make_model

log = tc.setup_logging(OUT / "logs" / "rf_01_cv_tuning.log")
dev, _ = tc.dev_holdout(tc.load_data())
log.info(f"Development: {len(dev)} rows, {dev.listing_id.nunique()} listings")

rows = []
t0 = time.time()
for target, fs in itertools.product(TARGETS, FEATURE_SETS):
    nums, cats = tc.feature_lists(fs)
    fwd, inv = tc.TARGET_TRANSFORMS[target]
    for mf, leaf in itertools.product(GRID["max_features"], GRID["min_samples_leaf"]):
        for k, tr, va in tc.cv_folds(dev):
            model = make_model(nums, cats, mf, leaf)
            model.fit(dev.loc[tr, nums + cats], fwd(dev.loc[tr, tc.TARGET]))
            pred = inv(model.predict(dev.loc[va, nums + cats]))
            rows.append({"target": target, "feature_set": fs, "max_features": mf,
                         "min_samples_leaf": leaf, "fold": k,
                         **tc.metrics(dev.loc[va, tc.TARGET], pred, dev.loc[va, "short_stay"])})
        last = pd.DataFrame(rows[-tc.N_FOLDS:])
        log.info(f"{target:>3} {fs:>4} max_features={mf:<4} min_samples_leaf={leaf} | "
                 f"MAE {last.mae.mean():7.2f} +/- {last.mae.std():5.2f} | {time.time() - t0:5.0f}s")

# Median baseline under the same folds, for reference.
for k, tr, va in tc.cv_folds(dev):
    pred = np.full(len(va), dev.loc[tr, tc.TARGET].median())
    rows.append({"target": "median_baseline", "feature_set": "-", "max_features": np.nan,
                 "min_samples_leaf": np.nan, "fold": k,
                 **tc.metrics(dev.loc[va, tc.TARGET], pred, dev.loc[va, "short_stay"])})

folds = pd.DataFrame(rows)
(OUT / "cv").mkdir(parents=True, exist_ok=True)
folds.to_csv(OUT / "cv" / "cv_fold_metrics.csv", index=False)
keys = ["target", "feature_set", "max_features", "min_samples_leaf"]
summary = (folds.groupby(keys, dropna=False)
           .agg(mae=("mae", "mean"), mae_sd=("mae", "std"), rmse=("rmse", "mean"),
                rmse_sd=("rmse", "std"), medae=("medae", "mean"), r2=("r2", "mean"),
                mae_short=("mae_short", "mean"), rmse_short=("rmse_short", "mean"))
           .reset_index().sort_values("mae"))
summary.to_csv(OUT / "cv" / "cv_summary.csv", index=False)

models = summary[summary.target != "median_baseline"]
best_each = models.groupby(["target", "feature_set"]).head(1)
best = models.iloc[0]
cfg = {"model": "Random Forest", "selection": "lowest mean CV MAE",
       "target": best.target, "feature_set": best.feature_set,
       "max_features": float(best.max_features), "min_samples_leaf": int(best.min_samples_leaf),
       "cv_mae": float(best.mae), "cv_mae_sd": float(best.mae_sd), "cv_rmse": float(best.rmse),
       "cv_mae_short": float(best.mae_short),
       "cv_median_baseline_mae": float(summary[summary.target == "median_baseline"].mae.iloc[0]),
       "best_per_target_featureset": best_each.to_dict(orient="records")}
(OUT / "cv" / "best_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
log.info("Best per target and feature set:\n" + best_each[keys + ["mae", "mae_sd"]].to_string(index=False))
log.info(f"Selected: {cfg['target']} / {cfg['feature_set']} / max_features={cfg['max_features']} / "
         f"min_samples_leaf={cfg['min_samples_leaf']}, CV MAE {cfg['cv_mae']:.2f}")
