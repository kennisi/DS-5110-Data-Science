# Predicting Nightly Airbnb Prices in Boston

Course project for DS 5110 Data Science. Authors: Zhiye Li, Muhan Li, Ziyi Wang.

## Abstract

Boston is a major destination for business, academic and leisure travel, and Airbnb is the main lodging alternative to hotels. This project uses two public Boston listing snapshots from Inside Airbnb (June 15 and September 19, 2026) to predict the nightly quoted price of an unseen listing and to examine how price relates to stay length, property characteristics, location and host attributes. We split the data into training and test sets by listing and compared three models: Ridge regression, Random Forest and CatBoost. All three models performed best with a log-price target and time features. On 831 test listings, CatBoost achieved a mean absolute error of about $78 per night, compared with $191 for a median baseline. The length of stay attached to a price quote was the strongest factor in the nightly price, followed by guest capacity, location, room type and bathroom type. This level of accuracy is enough to give travelers who are unfamiliar with Boston a rough sense of expected prices, but it is not precise enough to value an individual listing.

## Main Results

The table below reports holdout results on 831 listings and 1,421 records, in US dollars per night.

| Model | CV MAE | Holdout MAE | Holdout RMSE | Short-stay (≤7 nights) MAE | R² |
| --- | --- | --- | --- | --- | --- |
| Median baseline | 181.21 | 190.63 | 342.27 | 191.29 | −0.05 |
| Ridge | 98.23 | 102.36 | 220.56 | 112.40 | 0.56 |
| Random Forest | 77.19 | 83.89 | 216.51 | 88.39 | 0.58 |
| CatBoost | 73.55 | 78.12 | 207.13 | 82.52 | 0.62 |

## Data

The data come from the Boston, Massachusetts Detailed Listings files published by [Inside Airbnb](https://insideairbnb.com/get-the-data/) under the CC BY 4.0 license. We inspected four snapshots. The price field was empty in every row of the December 27, 2025 and March 28, 2026 snapshots, so only the June 15 and September 19 snapshots are used. These two raw files are stored in `data/raw/` and total about 4.6 MB. The other snapshots and the calendar and reviews files were not used and are not included.

To download the data again from the source, select the `listings.csv.gz` file for each date on the Inside Airbnb Boston page, rename the files to `boston_listings_2026-06-15.csv.gz` and `boston_listings_2026-09-19.csv.gz`, and place them in `data/raw/`.

## Repository Structure

```
Project/
├── data/
│   ├── raw/                     the two raw snapshots
│   └── processed/               modeling table, fixed split, feature manifest, missingness audit (created by step 1)
├── src/
│   ├── 01_data_preparation/     data cleaning and feature construction (R)
│   ├── 02_eda_ridge/            exploratory analysis and Ridge baseline (R)
│   ├── 03_tree_models/          Random Forest and CatBoost (Python)
│   └── 04_report_analysis/      model comparison, high-price check, report figures (Python)
├── results/                     cross-validation and holdout result tables for each model
├── figures/                     report figures (PDF and PNG)
├── report/                      final report PDF
└── requirements.txt             Python dependencies
```

## Reproduction

Run all commands from the `Project/` directory. Random seeds are fixed: 5330 for the split and 5110 for the models. The holdout set is evaluated only once, after the model settings are finalized.

**Step 1: Data preparation (R).** This step combines the two snapshots, converts prices to numeric values, builds the features and creates a fixed split grouped by listing (20% of listings held out, the rest divided into 5 folds).

```
Rscript src/01_data_preparation/prepare_data.R data/raw/boston_listings_2026-06-15.csv.gz data/raw/boston_listings_2026-09-19.csv.gz data/processed
```

**Step 2: Ridge baseline (R, requires glmnet).** Without the `holdout` argument the script runs cross-validation only; with it, the script also evaluates the holdout set.

```
Rscript src/02_eda_ridge/ridge_baseline.R data/processed/modeling_data.csv results/ridge holdout
```

**Step 3: Tree models (Python).** Each model is tuned first and then evaluated in a final run.

```
python src/03_tree_models/rf_01_cv_tuning.py        # about 10 minutes
python src/03_tree_models/rf_02_final_holdout.py    # about 30 seconds
python src/03_tree_models/cb_01_cv_tuning.py        # about 35 minutes
python src/03_tree_models/cb_02_final_holdout.py    # about 1 minute
```

Run times were measured on a 4-core laptop CPU. No GPU is required.

**Step 4: Model comparison, exploratory analysis and report figures.**

```
python src/04_report_analysis/model_comparison.py
Rscript src/02_eda_ridge/eda.R data/processed/modeling_data.csv results/comparison/model_comparison.csv results/ridge/ridge_model_comparison.csv results/eda
python src/04_report_analysis/high_price_check.py
python src/04_report_analysis/descriptive_stats.py
python src/04_report_analysis/make_figures.py
```

## Environment

Python 3.10, with the dependencies listed in `requirements.txt` (numpy, pandas, scikit-learn, CatBoost, matplotlib). R 4.x: data preparation uses base R only, and the exploratory analysis and Ridge baseline use dplyr, tidyr, readr, ggplot2 and glmnet.
