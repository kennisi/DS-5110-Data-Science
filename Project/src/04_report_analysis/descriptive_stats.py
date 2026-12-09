"""Descriptive numbers quoted in the report text. Writes results/comparison/descriptive_stats.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_tree_models"))
import tree_common as tc  # noqa: E402

df = tc.load_data()
dev, hold = tc.dev_holdout(df)

raw = pd.concat([pd.read_csv(tc.PROJECT / "data" / "raw" / f"boston_listings_{d}.csv.gz", dtype=str,
                             keep_default_na=False)
                 for d in ("2026-06-15", "2026-09-19")])
price = pd.to_numeric(raw.price.str.replace(r"[$,]", "", regex=True), errors="coerce")
raw = raw[price > 0]
nights = (pd.to_datetime(raw.price_quote_checkout_date) - pd.to_datetime(raw.price_quote_checkin_date)).dt.days
long_quotes = raw.price_quote_raw[nights >= 28]

stats = {
    "priced_observations": len(df),
    "listings": df.listing_id.nunique(),
    "listings_priced_in_both_snapshots": int(df.groupby("listing_id").size().eq(2).sum()),
    "share_quotes_28_nights_or_more": (df.stay_nights >= 28).mean(),
    "share_quote_length_equal_to_minimum_nights": (nights == pd.to_numeric(raw.minimum_nights)).mean(),
    "share_28plus_quotes_with_monthly_price_item": long_quotes.str.contains("monthly", case=False).mean(),
    "development_median_price": dev.price_usd.median(),
    "development_mean_price": dev.price_usd.mean(),
    "development_p95_price": dev.price_usd.quantile(0.95),
    "development_max_price": dev.price_usd.max(),
    "holdout_median_price": hold.price_usd.median(),
    "share_shared_bathroom": df.shared_bath.mean(),
}
out = pd.DataFrame({"statistic": list(stats), "value": list(stats.values())})
(tc.RESULTS / "comparison").mkdir(parents=True, exist_ok=True)
out.round(4).to_csv(tc.RESULTS / "comparison" / "descriptive_stats.csv", index=False)
print(out.round(4).to_string(index=False))
