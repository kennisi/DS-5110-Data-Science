"""Compare Ridge, Random Forest and CatBoost on the holdout listings.

Writes results/comparison/:
  model_comparison.csv   CV and holdout metrics for the three models and the median baseline
  pairwise_bootstrap.csv paired bootstrap of MAE differences, resampling listings (5,000 draws)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_tree_models"))
import tree_common as tc  # noqa: E402

R = tc.RESULTS
OUT = R / "comparison"
OUT.mkdir(parents=True, exist_ok=True)
key = ["listing_id", "snapshot_date"]
dev, hold = tc.dev_holdout(tc.load_data())

# ------------------------------------------------------------------ metrics table
rows = []
for name, folder in [("CatBoost", "catboost"), ("Random Forest", "random_forest")]:
    cfg = json.loads((R / folder / "cv" / "best_config.json").read_text(encoding="utf-8"))
    hm = pd.read_csv(R / folder / "final" / "holdout_metrics.csv").set_index("model").loc[name]
    rows.append({"model": name, "cv_mae": cfg["cv_mae"], "cv_mae_sd": cfg["cv_mae_sd"],
                 "holdout_mae": hm.mae, "holdout_rmse": hm.rmse, "holdout_medae": hm.medae,
                 "holdout_mae_short": hm.mae_short, "holdout_rmse_short": hm.rmse_short,
                 "holdout_r2": hm.r2})
ridge = pd.read_csv(R / "ridge" / "ridge_model_comparison.csv")
rows += ridge.to_dict(orient="records")
table = pd.DataFrame(rows).sort_values("holdout_mae")
# The baseline CV MAE uses the same folds in every script; take it from the Random Forest run.
rf_cfg = json.loads((R / "random_forest" / "cv" / "best_config.json").read_text(encoding="utf-8"))
table.loc[table.model == "Median baseline", "cv_mae"] = rf_cfg["cv_median_baseline_mae"]
table.round(2).to_csv(OUT / "model_comparison.csv", index=False)
print(table.round(2).to_string(index=False))

# ------------------------------------------------------------------ paired bootstrap
p = hold[key + [tc.TARGET]]
for name, path, col in [("Ridge", R / "ridge" / "ridge_holdout_predictions.csv", "pred_ridge"),
                        ("Random Forest", R / "random_forest" / "final" / "holdout_predictions.csv", "pred"),
                        ("CatBoost", R / "catboost" / "final" / "holdout_predictions.csv", "pred")]:
    pred = pd.read_csv(path, dtype={"listing_id": str})[key + [col]].rename(columns={col: name})
    p = p.merge(pred, on=key, validate="1:1")
assert len(p) == len(hold)

ids = p.listing_id.unique()
rng = np.random.default_rng(tc.SEED)
draws = [rng.integers(0, len(ids), len(ids)) for _ in range(5000)]   # same draws for every pair
out = []
for a, b in [("Ridge", "CatBoost"), ("Ridge", "Random Forest"), ("Random Forest", "CatBoost")]:
    d = (p[a] - p[tc.TARGET]).abs() - (p[b] - p[tc.TARGET]).abs()
    g = d.groupby(p.listing_id)
    s, c = g.sum().reindex(ids).to_numpy(), g.size().reindex(ids).to_numpy()
    boot = np.array([s[i].sum() / c[i].sum() for i in draws])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.append({"comparison": f"MAE({a}) - MAE({b})", "mae_difference": d.mean(), "ci_low": lo,
                "ci_high": hi, "share_rows_second_better": float((d > 0).mean()),
                "n_listings": len(ids), "n_boot": len(draws)})
boot_table = pd.DataFrame(out)
boot_table.round(3).to_csv(OUT / "pairwise_bootstrap.csv", index=False)
print(boot_table.round(2).to_string(index=False))
