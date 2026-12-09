"""Report figures (IEEE two-column layout, single-column width, grayscale).

Every figure is one column wide so it can be placed directly after the paragraph that
cites it. Figures carry no titles; numbers and captions are set in the report.
Exploratory figures use development observations only; the model comparison uses the
three sets of holdout predictions. Each figure is saved as PDF and PNG in figures/.
  fig1_stay_length          nightly price by quoted stay length
  fig2_within_listing       within-listing change in short-stay price between snapshots
  fig3_mae_by_group         holdout MAE of the three models by stay length (a) and room type (b)
  fig4_importance           CatBoost permutation importance
  figA1_price_distribution  price on the original and log scales (appendix)
  figA2_missingness         missingness by snapshot (appendix)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_tree_models"))
import tree_common as tc  # noqa: E402

HERE = tc.PROJECT / "figures"
HERE.mkdir(exist_ok=True)
R = tc.RESULTS

# ---------------------------------------------------------------- style (grayscale)
BLACK, DARK, MID, LIGHT, PALE = "#222222", "#4d4d4d", "#8c8c8c", "#c8c8c8", "#e8e8e8"
GRID = "#e6e6e6"
# CatBoost (best) darkest, Ridge lightest; light bars get a thin dark edge
MODEL_STYLE = {"Ridge": dict(color=LIGHT, edgecolor=DARK, linewidth=0.5),
               "Random Forest": dict(color=MID, edgecolor=DARK, linewidth=0.5),
               "CatBoost": dict(color=BLACK, edgecolor=BLACK, linewidth=0.5)}
COL_W = 3.45                                               # IEEE column width (inches)
plt.rcParams.update({
    # Sizes match the printed page: captions 8 pt, body 10 pt, no figure text below 7.5 pt
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "text.color": BLACK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})
BANDS = ["1 night", "2–7", "8–27", "28–31 (monthly)", "32–89", "90+"]
BAND_EDGES = [0, 1, 7, 27, 31, 89, 10_000]
BAND_LABELS = ["1 night", "2–7 nights", "8–27 nights", "28–31 nights", "32–89 nights", "90+ nights"]
dollar = FuncFormatter(lambda v, _: f"${v:,.0f}")


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def band(nights):
    return pd.cut(nights, BAND_EDGES, labels=BANDS)


def two_line(label, n):
    """Category on the first line and sample size on the second."""
    if label.startswith("28–31"):
        return f"{label}\n(monthly, n={n:,})"
    return f"{label}\n(n={n:,})"


LABELS = {"stay_nights": "Stay length (nights)", "accommodates": "Guest capacity",
          "latitude": "Latitude", "longitude": "Longitude", "room_type": "Room type",
          "bathrooms": "Bathrooms", "reviews_per_month": "Reviews per month",
          "bedrooms": "Bedrooms", "lead_days": "Lead time (days)",
          "property_type": "Property type", "neighborhood": "Neighborhood", "beds": "Beds",
          "shared_bath": "Shared bathroom", "host_listings_count": "Host listing count",
          "number_of_reviews": "Number of reviews", "review_scores_rating": "Review rating",
          "host_tenure_years": "Host tenure (years)", "has_reviews": "Has reviews",
          "superhost": "Superhost", "snapshot_date": "Snapshot date",
          "checkin_month": "Check-in month"}


def feature_label(f):
    if f.startswith("amenity_"):
        return "Amenity: " + f[8:].replace("_", " ")
    return LABELS.get(f, f)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=8.5, color=BLACK, pad=4)


df = tc.load_data()
dev, hold = tc.dev_holdout(df)
dev = dev.assign(band=band(dev.stay_nights))

# ---------------------------------------------------------------- Figure 1
# Horizontal box plot; medians are printed above the boxes
fig, ax = plt.subplots(figsize=(COL_W, 3.0))
data = [np.log10(dev.loc[dev.band == b, "price_usd"]) for b in BANDS]
pos = np.arange(len(BANDS))[::-1] + 1
ax.boxplot(data, positions=pos, vert=False, widths=0.5, patch_artist=True, showfliers=True,
           medianprops=dict(color=BLACK, linewidth=1.4),
           boxprops=dict(facecolor=PALE, edgecolor=DARK, linewidth=0.7),
           whiskerprops=dict(color=DARK, linewidth=0.7), capprops=dict(color=DARK, linewidth=0.7),
           flierprops=dict(marker="o", markersize=1.8, markerfacecolor=MID, markeredgecolor="none",
                           alpha=0.5))
ticks = [10, 30, 100, 300, 1000, 3000]
ax.set_xticks(np.log10(ticks))
ax.set_xticklabels([f"${t:,}" for t in ticks])
ax.set_yticks(pos)
ax.set_yticklabels([two_line(lab, len(d)) for lab, d in zip(BAND_LABELS, data)])
for y_, d in zip(pos, data):
    ax.text(np.median(d), y_ + 0.29, f"${10 ** np.median(d):.0f}", ha="center", va="bottom",
            fontsize=7.5, color=BLACK)
ax.set_xlim(np.log10(5), np.log10(6000))
ax.set_ylim(0.45, len(BANDS) + 0.85)
ax.set_xlabel("Nightly price (log scale)")
grid(ax, "x")
save(fig, "fig1_stay_length")

# ---------------------------------------------------------------- Figure 2
w = dev.pivot_table(index="listing_id", columns="snapshot_date", values=["price_usd", "short_stay"])
w = w.dropna()
both_short = w[(w["short_stay"]["2026-06-15"] == 1) & (w["short_stay"]["2026-09-19"] == 1)]
chg = 100 * (both_short["price_usd"]["2026-09-19"] / both_short["price_usd"]["2026-06-15"] - 1)
med = chg.median()
fig, ax = plt.subplots(figsize=(COL_W, 2.4))
ax.hist(chg.clip(-80, 149.9), bins=np.arange(-80, 151, 10), color=MID, edgecolor="white", linewidth=0.5)
ax.axvline(med, color=BLACK, linestyle="--", linewidth=0.9)
ax.text(med + 4, ax.get_ylim()[1] * 0.95, f"Median {med:.1f}%", fontsize=8, color=BLACK, va="top")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
ax.set_xticks(range(-80, 151, 40))
ax.set_xlabel("Price change from June 15 to Sept. 19")
ax.set_ylabel("Listings")
grid(ax)
save(fig, "fig2_within_listing")
fig2_stats = dict(listings=len(chg), median=med, down10=(chg < -10).mean(), up10=(chg > 10).mean())

# ---------------------------------------------------------------- Figure 3 (two stacked panels)
key = ["listing_id", "snapshot_date"]
p = (hold[key + ["price_usd", "stay_nights", "room_type"]]
     .merge(pd.read_csv(R / "ridge/ridge_holdout_predictions.csv",
                        dtype={"listing_id": str})[key + ["pred_ridge"]], on=key)
     .merge(pd.read_csv(R / "random_forest/final/holdout_predictions.csv",
                        dtype={"listing_id": str})[key + ["pred"]].rename(columns={"pred": "pred_rf"}), on=key)
     .merge(pd.read_csv(R / "catboost/final/holdout_predictions.csv",
                        dtype={"listing_id": str})[key + ["pred"]].rename(columns={"pred": "pred_cb"}), on=key))
assert len(p) == len(hold) == 1421
p["band"] = band(p.stay_nights)
cols = {"Ridge": "pred_ridge", "Random Forest": "pred_rf", "CatBoost": "pred_cb"}
for m, c in cols.items():
    p[f"ae_{m}"] = (p[c] - p.price_usd).abs()


def panel(ax, gcol, levels, labels):
    g = p.groupby(gcol, observed=True)
    n = g.size().reindex(levels)
    y = np.arange(len(levels))[::-1]
    h = 0.26
    for j, m in enumerate(cols):
        v = g[f"ae_{m}"].mean().reindex(levels)
        ax.barh(y + (1 - j) * h, v, height=h - 0.03, label=m, **MODEL_STYLE[m])
    ax.set_yticks(y)
    ax.set_yticklabels([two_line(lab, k) for lab, k in zip(labels, n)])
    ax.xaxis.set_major_formatter(dollar)
    ax.set_xlim(0, 160)
    ax.set_xticks(range(0, 161, 40))
    grid(ax, "x")


fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.4),
                         gridspec_kw={"height_ratios": [6, 3], "hspace": 0.42})
panel(axes[0], "band", BANDS, BAND_LABELS)
panel_title(axes[0], "(a) By quoted stay length")
rooms = ["Entire home/apt", "Private room", "Hotel room"]
panel(axes[1], "room_type", rooms, ["Entire home", "Private room", "Hotel room"])
panel_title(axes[1], "(b) By room type")
axes[1].set_xlabel("Holdout MAE (USD per night)")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.55, 0.985), ncol=3, frameon=False,
           handlelength=1.1, handleheight=0.8, columnspacing=1.2)
save(fig, "fig3_mae_by_group")
fig3_table = pd.concat([
    p.groupby("band", observed=True)[[f"ae_{m}" for m in cols]].mean().assign(n=p.groupby("band", observed=True).size()),
    p.groupby("room_type")[[f"ae_{m}" for m in cols]].mean().assign(n=p.groupby("room_type").size())])
fig3_table.round(2).to_csv(HERE / "fig3_data.csv")

# ---------------------------------------------------------------- Figure 4
imp = pd.read_csv(R / "catboost/final/permutation_importance.csv").head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(COL_W, 2.9))
ax.barh([feature_label(f) for f in imp.feature], imp.mae_increase_mean, color=MID, height=0.65,
        xerr=imp.mae_increase_std, error_kw=dict(ecolor=BLACK, elinewidth=0.7, capsize=1.5))
for yy, (v, s) in enumerate(zip(imp.mae_increase_mean, imp.mae_increase_std)):
    ax.text(v + s + 0.8, yy, f"${v:.1f}", va="center", fontsize=7.5, color=BLACK)
ax.xaxis.set_major_formatter(dollar)
ax.set_xlim(0, imp.mae_increase_mean.max() * 1.28)
ax.set_xlabel("Increase in holdout MAE when shuffled (USD)")
grid(ax, "x")
save(fig, "fig4_importance")

# ---------------------------------------------------------------- Figure A1 (two stacked panels)
fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.9), gridspec_kw={"hspace": 0.62})
axes[0].hist(dev.price_usd, bins=60, color=MID, edgecolor="white", linewidth=0.3)
axes[0].xaxis.set_major_formatter(dollar)
axes[0].set_xlabel("Nightly price (USD)")
axes[1].hist(np.log10(dev.price_usd), bins=50, color=MID, edgecolor="white", linewidth=0.3)
axes[1].set_xticks(np.log10([10, 30, 100, 300, 1000, 3000]))
axes[1].set_xticklabels(["$10", "$30", "$100", "$300", "$1,000", "$3,000"])
axes[1].set_xlabel("Nightly price (log scale)")
for a, t in zip(axes, ["(a) Original scale", "(b) Log scale"]):
    a.set_ylabel("Observations")
    panel_title(a, t)
    grid(a)
save(fig, "figA1_price_distribution")

# ---------------------------------------------------------------- Figure A2
fields = {"bedrooms": "Bedrooms", "review_scores_rating": "Review rating", "beds": "Beds",
          "shared_bath": "Shared bathroom", "bathrooms": "Bathrooms"}
miss = dev.groupby("snapshot_date")[list(fields)].apply(lambda x: 100 * x.isna().mean()).T
fig, ax = plt.subplots(figsize=(COL_W, 2.5))
y = np.arange(len(fields))[::-1]
for j, (snap, lab, style) in enumerate([("2026-06-15", "June 15", dict(color=DARK, edgecolor=DARK)),
                                        ("2026-09-19", "September 19", dict(color=LIGHT, edgecolor=DARK))]):
    v = miss[snap].reindex(list(fields))
    ax.barh(y + (0.5 - j) * 0.36, v, height=0.33, label=lab, linewidth=0.5, **style)
    for yy, vv in zip(y + (0.5 - j) * 0.36, v):
        ax.text(vv + 0.4, yy, f"{vv:.1f}%", va="center", fontsize=7.5, color=BLACK)
ax.set_yticks(y)
ax.set_yticklabels(list(fields.values()))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_xlim(0, miss.values.max() * 1.25)
ax.set_xlabel("Share of development records missing")
ax.legend(loc="lower right", frameon=False, handlelength=1, handleheight=0.8)
grid(ax, "x")
save(fig, "figA2_missingness")

print("Figure 1 medians:", {b: round(float(10 ** np.median(d)), 2) for b, d in zip(BANDS, data)})
print("Figure 2:", {k: round(float(v), 3) for k, v in fig2_stats.items()})
print("Figure 3 data:\n", fig3_table.round(2).to_string())
