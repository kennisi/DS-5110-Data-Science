"""Shared code for the Random Forest and CatBoost models.

Both models use the same modeling table, the same saved listing-level split,
the same feature sets and the same evaluation metrics, all defined here.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"

SEED = 5110
TARGET = "price_usd"
N_FOLDS = 5
CATEGORICAL = ["neighborhood", "room_type", "property_type", "superhost", "snapshot_date",
               "checkin_month"]
# Columns that must be read as text (long listing IDs, two-digit months).
STR_COLS = {"listing_id": str, "snapshot_date": str, "checkin_month": str, "split": str,
            "neighborhood": str, "room_type": str, "property_type": str, "superhost": str}


def setup_logging(log_path: Path | None = None) -> logging.Logger:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logger = logging.getLogger("tree_models")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, mode="w", encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


# ------------------------------------------------------------------ data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA / "modeling_data.csv", dtype=STR_COLS, na_values=[""])
    split = pd.read_csv(DATA / "listing_split.csv", dtype={"listing_id": str})
    check = df[["listing_id", "split", "cv_fold"]].merge(split, on="listing_id", suffixes=("", "_saved"))
    assert len(check) == len(df)
    assert (check["split"] == check["split_saved"]).all()
    assert check["cv_fold"].fillna(-1).eq(check["cv_fold_saved"].fillna(-1)).all()
    return df


def feature_lists(feature_set: str) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) predictors for feature_set "base" or "time"."""
    manifest = pd.read_csv(DATA / "feature_manifest.csv")
    cols = manifest.loc[manifest.role == "base_predictor", "field"].tolist()
    if feature_set == "time":
        cols += manifest.loc[manifest.role == "time_predictor", "field"].tolist()
    cats = [c for c in cols if c in CATEGORICAL]
    return [c for c in cols if c not in cats], cats


def dev_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev = df[df["split"] == "train"].reset_index(drop=True)
    hold = df[df["split"] == "test"].reset_index(drop=True)
    assert not set(dev.listing_id) & set(hold.listing_id)
    return dev, hold


def cv_folds(dev: pd.DataFrame):
    """Yield (fold, train_idx, valid_idx) using the saved fold assignment."""
    for k in range(1, N_FOLDS + 1):
        valid = dev["cv_fold"] == k
        yield k, np.where(~valid)[0], np.where(valid)[0]


def inner_split(listing_ids: pd.Series, frac: float, seed: int):
    """Hold out a share of the training-fold listings for early stopping."""
    ids = np.array(sorted(listing_ids.unique()))
    rng = np.random.default_rng(seed)
    held = set(rng.choice(ids, size=int(round(frac * len(ids))), replace=False))
    mask = listing_ids.isin(held).to_numpy()
    return np.where(~mask)[0], np.where(mask)[0]


# ------------------------------------------------------------------ evaluation
# Log models are trained on log price and evaluated after converting back to dollars.
TARGET_TRANSFORMS = {
    "raw": (lambda y: np.asarray(y, float), lambda z: np.asarray(z, float)),
    "log": (lambda y: np.log(np.asarray(y, float)), lambda z: np.exp(np.asarray(z, float))),
}


def metrics(y_true, y_pred, short_stay) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    short = np.asarray(short_stay) == 1
    err = y_pred - y_true
    return {"n": len(y_true),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "medae": float(np.median(np.abs(err))),
            "n_short": int(short.sum()),
            "mae_short": float(np.mean(np.abs(err[short]))),
            "rmse_short": float(np.sqrt(np.mean(err[short] ** 2))),
            "r2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2))}


def stay_band(nights: pd.Series) -> pd.Series:
    return pd.cut(nights, [0, 1, 7, 27, 31, 89, 10_000],
                  labels=["1 night", "2-7 nights", "8-27 nights", "28-31 nights (monthly)",
                          "32-89 nights", "90+ nights"])


def group_errors(frame: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    """Holdout MAE by room type, stay length, snapshot and neighborhood."""
    f = frame.assign(abs_err=(frame[pred_col] - frame[TARGET]).abs(),
                     stay_band=stay_band(frame["stay_nights"]))
    rows = []
    for g in ["room_type", "stay_band", "snapshot_date", "neighborhood"]:
        t = f.groupby(g, observed=True).agg(n=(TARGET, "size"), median_price=(TARGET, "median"),
                                            mae=("abs_err", "mean")).reset_index()
        t[g] = t[g].astype(str)
        t.insert(0, "group_by", g)
        rows.append(t.rename(columns={g: "level"}))
    out = pd.concat(rows, ignore_index=True)
    out["mae_over_median_price"] = out["mae"] / out["median_price"]
    return out


def permutation_importance_mae(predict_fn, X: pd.DataFrame, y, columns, n_repeats=10, seed=SEED):
    """Increase in dollar MAE after shuffling one column (same routine for both models)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    base = np.mean(np.abs(predict_fn(X) - y))
    rows = []
    for c in columns:
        incs = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = Xp[c].to_numpy()[rng.permutation(len(Xp))]
            incs.append(np.mean(np.abs(predict_fn(Xp) - y)) - base)
        rows.append({"feature": c, "mae_increase_mean": float(np.mean(incs)),
                     "mae_increase_std": float(np.std(incs, ddof=1))})
    return pd.DataFrame(rows).sort_values("mae_increase_mean", ascending=False), float(base)


def final_report(name, predict_fn, X_hold, hold, dev, out_dir: Path, log, n_repeats=10):
    """Holdout metrics, median baseline, group errors and permutation importance."""
    out = out_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    pred = predict_fn(X_hold)
    baseline = np.full(len(hold), dev[TARGET].median())
    res = pd.DataFrame([{"model": name, **metrics(hold[TARGET], pred, hold["short_stay"])},
                        {"model": "Median baseline",
                         **metrics(hold[TARGET], baseline, hold["short_stay"])}])
    res.to_csv(out / "holdout_metrics.csv", index=False)

    keep = ["listing_id", "snapshot_date", "short_stay", "stay_nights", "room_type",
            "neighborhood", TARGET]
    preds = hold[keep].assign(pred=pred)
    preds.to_csv(out / "holdout_predictions.csv", index=False)
    group_errors(preds).to_csv(out / "holdout_group_errors.csv", index=False)
    log.info("Holdout metrics:\n" + res.round(2).to_string(index=False))

    imp, _ = permutation_importance_mae(predict_fn, X_hold, hold[TARGET], list(X_hold.columns),
                                        n_repeats=n_repeats)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    log.info("Permutation importance (top 10):\n" + imp.head(10).round(2).to_string(index=False))
    return res, imp
