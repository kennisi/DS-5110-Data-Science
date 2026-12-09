"""Inspect unusually high prices before deciding whether they are errors.

Scope: the top 1% of nightly prices among all 7,179 priced observations. The check is
descriptive and no observation is removed. For each quote it records the median price
of comparable listings (same room type and guest capacity), the same listing's price in
the other snapshot, the number of same-priced listings from the same host, the implied
total for the quoted stay, the review count and the availability in the next year.

Writes results/high_price_check/: high_price_check.csv and high_price_summary.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_tree_models"))
import tree_common as tc  # noqa: E402

OUT = tc.RESULTS / "high_price_check"
OUT.mkdir(parents=True, exist_ok=True)
RAW = [tc.PROJECT / "data" / "raw" / f"boston_listings_{d}.csv.gz" for d in ("2026-06-15", "2026-09-19")]
key = ["listing_id", "snapshot_date"]

df = tc.load_data()
raw = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False,
                             usecols=["id", "scrape_id", "host_id", "availability_365", "name"])
                 for f in RAW])
raw["snapshot_date"] = pd.to_datetime(raw.scrape_id.str[:8]).dt.strftime("%Y-%m-%d")
df = df.merge(raw.rename(columns={"id": "listing_id"}).drop(columns="scrape_id"), on=key)
df["availability_365"] = pd.to_numeric(df.availability_365)

# Comparable listings: same room type and guest capacity (8 or more guests pooled).
df["cap_group"] = df.accommodates.clip(upper=8)
df["peer_median"] = df.groupby(["room_type", "cap_group"]).price_usd.transform("median")
df["x_peer"] = df.price_usd / df.peer_median
other = df[key + ["price_usd"]].copy()
other["snapshot_date"] = other.snapshot_date.map({"2026-06-15": "2026-09-19", "2026-09-19": "2026-06-15"})
df = df.merge(other.rename(columns={"price_usd": "other_snapshot_price"}), on=key, how="left")
df["ratio_other"] = df.price_usd / df.other_snapshot_price
df["same_host_same_price"] = df.groupby(["host_id", "snapshot_date", "price_usd"]).listing_id.transform("size")
df["quote_total"] = df.price_usd * df.stay_nights

cut = df.price_usd.quantile(0.99)
hi = df[df.price_usd >= cut].copy()


def classify(r):
    if r.accommodates <= 4 and r.x_peer >= 5:
        return "implausible"                    # small unit priced at 5x its peers or more
    if r.accommodates >= 8 or (r.bedrooms or 0) >= 4:
        return "large_property"
    if r.same_host_same_price >= 3:
        return "same_host_block"
    return "upscale"


hi["category"] = hi.apply(classify, axis=1)
for name, path, col in [("catboost", tc.RESULTS / "catboost/final/holdout_predictions.csv", "pred"),
                        ("rf", tc.RESULTS / "random_forest/final/holdout_predictions.csv", "pred"),
                        ("ridge", tc.RESULTS / "ridge/ridge_holdout_predictions.csv", "pred_ridge")]:
    t = pd.read_csv(path, dtype={"listing_id": str})[key + [col]].rename(columns={col: f"pred_{name}"})
    hi = hi.merge(t, on=key, how="left")

cols = ["listing_id", "snapshot_date", "split", "category", "price_usd", "stay_nights", "quote_total",
        "room_type", "property_type", "accommodates", "bedrooms", "bathrooms", "number_of_reviews",
        "availability_365", "peer_median", "x_peer", "other_snapshot_price", "ratio_other",
        "same_host_same_price", "pred_catboost", "pred_rf", "pred_ridge"]
hi = hi.sort_values("price_usd", ascending=False)[cols]
hi.round(2).to_csv(OUT / "high_price_check.csv", index=False)
summary = hi.groupby("category").agg(rows=("listing_id", "size"), listings=("listing_id", "nunique"),
                                     median_price=("price_usd", "median"),
                                     in_holdout=("split", lambda s: (s == "test").sum())).reset_index()

# Share of the CatBoost holdout error that comes from these quotes.
hold = df[df.split == "test"].merge(
    pd.read_csv(tc.RESULTS / "catboost/final/holdout_predictions.csv", dtype={"listing_id": str})[key + ["pred"]],
    on=key)
err = (hold.pred - hold.price_usd).abs()
top = hold.price_usd >= cut
impact = {"threshold": cut, "holdout_rows": int(top.sum()), "holdout_share": top.mean(),
          "share_abs_error": err[top].sum() / err.sum(),
          "share_squared_error": (err[top] ** 2).sum() / (err ** 2).sum(),
          "mae_without": err[~top].mean(), "rmse_without": float(np.sqrt((err[~top] ** 2).mean()))}
summary.to_csv(OUT / "high_price_summary.csv", index=False)
pd.DataFrame([impact]).round(4).to_csv(OUT / "high_price_impact.csv", index=False)
print(f"Threshold (99th percentile): ${cut:,.2f}; {len(hi)} rows, {hi.listing_id.nunique()} listings")
print(summary.to_string(index=False))
print({k: round(float(v), 4) for k, v in impact.items()})
