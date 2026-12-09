"""CatBoost: five-fold grouped cross-validation on the development listings, in two stages.

Stage A fixes depth=6 and l2_leaf_reg=3 and compares target (raw, log) x feature set
(base, time). Stage B tunes depth x l2_leaf_reg for the stage A winner. Early stopping
uses listings held out from each training fold; the validation fold is only scored.
Completed configurations are saved after each run, so an interrupted run can resume.
Writes results/catboost/cv/: cv_fold_metrics.csv, cv_summary.csv, best_config.json.
"""
import itertools
import json
import time

import numpy as np
import pandas as pd

import tree_common as tc
from cb_model import (FEATURE_SETS, GRID_B, LEARNING_RATE, OUT, STAGE_A, TARGETS,
                      fit_with_inner_es, prepare_X)

log = tc.setup_logging(OUT / "logs" / "cb_01_cv_tuning.log")
(OUT / "cv").mkdir(parents=True, exist_ok=True)
FOLD_CSV = OUT / "cv" / "cv_fold_metrics.csv"
dev, _ = tc.dev_holdout(tc.load_data())
done = pd.read_csv(FOLD_CSV) if FOLD_CSV.exists() else pd.DataFrame()
t0 = time.time()


def tag(target, fs, depth, l2):
    return f"{target}_{fs}_d{depth}_l2{l2:g}"


def run_config(stage, target, fs, depth, l2):
    global done
    key = tag(target, fs, depth, l2)
    if len(done) and (done["config"] == key).sum() == tc.N_FOLDS:
        log.info(f"Already done: {key}")
        return
    nums, cats = tc.feature_lists(fs)
    fwd, inv = tc.TARGET_TRANSFORMS[target]
    X = prepare_X(dev, nums, cats)
    rows = []
    for k, tr, va in tc.cv_folds(dev):
        start = time.time()
        m, best_it = fit_with_inner_es(X.iloc[tr], fwd(dev.loc[tr, tc.TARGET]),
                                       dev.loc[tr, "listing_id"], cats, depth, l2, seed=tc.SEED + k)
        pred = inv(m.predict(X.iloc[va]))
        rows.append({"stage": stage, "config": key, "target": target, "feature_set": fs,
                     "depth": depth, "l2_leaf_reg": l2, "learning_rate": LEARNING_RATE,
                     "fold": k, "best_iteration": best_it, "fit_seconds": time.time() - start,
                     **tc.metrics(dev.loc[va, tc.TARGET], pred, dev.loc[va, "short_stay"])})
    r = pd.DataFrame(rows)
    done = pd.concat([done, r], ignore_index=True)
    done.to_csv(FOLD_CSV, index=False)
    log.info(f"[{stage}] {key:<18} | MAE {r.mae.mean():7.2f} +/- {r.mae.std():5.2f} | "
             f"trees {r.best_iteration.mean():6.0f} | {time.time() - t0:5.0f}s")


def summarize(frame):
    return (frame.groupby(["stage", "config", "target", "feature_set", "depth", "l2_leaf_reg"])
            .agg(mae=("mae", "mean"), mae_sd=("mae", "std"), rmse=("rmse", "mean"),
                 rmse_sd=("rmse", "std"), medae=("medae", "mean"), r2=("r2", "mean"),
                 mae_short=("mae_short", "mean"), rmse_short=("rmse_short", "mean"),
                 best_iteration=("best_iteration", "mean"), fit_seconds=("fit_seconds", "mean"))
            .reset_index().sort_values("mae"))


for target, fs in itertools.product(TARGETS, FEATURE_SETS):
    run_config("A", target, fs, STAGE_A["depth"], STAGE_A["l2_leaf_reg"])
stage_a = summarize(done[done.stage == "A"])
win = stage_a.iloc[0]
log.info(f"Stage A winner: {win.target} / {win.feature_set} (MAE {win.mae:.2f})")

for depth, l2 in itertools.product(GRID_B["depth"], GRID_B["l2_leaf_reg"]):
    if depth == STAGE_A["depth"] and l2 == STAGE_A["l2_leaf_reg"]:
        continue                      # already run in stage A
    run_config("B", win.target, win.feature_set, depth, l2)

summary = summarize(done)
summary.to_csv(OUT / "cv" / "cv_summary.csv", index=False)
baseline_mae = float(np.mean([np.mean(np.abs(dev.loc[va, tc.TARGET] - dev.loc[tr, tc.TARGET].median()))
                              for _, tr, va in tc.cv_folds(dev)]))
cand = summary[(summary.target == win.target) & (summary.feature_set == win.feature_set)]
best = cand.iloc[0]
cfg = {"model": "CatBoost",
       "selection": "stage A picks target and feature set; stage B picks depth and l2 by CV MAE",
       "target": best.target, "feature_set": best.feature_set, "depth": int(best.depth),
       "l2_leaf_reg": float(best.l2_leaf_reg), "learning_rate": LEARNING_RATE,
       # Trees for the final fit on all development listings: mean early-stopping result.
       "final_iterations": int(round(done[done.config == best.config].best_iteration.mean())),
       "cv_mae": float(best.mae), "cv_mae_sd": float(best.mae_sd), "cv_rmse": float(best.rmse),
       "cv_mae_short": float(best.mae_short), "cv_median_baseline_mae": baseline_mae,
       "stage_a": stage_a.to_dict(orient="records")}
(OUT / "cv" / "best_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
log.info("CV summary:\n" + summary[["stage", "config", "mae", "mae_sd", "best_iteration"]]
         .round(2).to_string(index=False))
log.info(f"Selected: {best.config}, CV MAE {best.mae:.2f}, final trees {cfg['final_iterations']}")
