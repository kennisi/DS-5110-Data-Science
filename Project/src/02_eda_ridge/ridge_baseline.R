# Ridge regression baseline for Boston Airbnb nightly prices
#
# Usage:  Rscript ridge_baseline.R <feature_table.csv> <output_dir> [holdout]
#   feature_table.csv : data/processed/modeling_data.csv (same table the tree models use)
#   output_dir        : folder for the result tables
#   holdout           : add this word ONLY for the final run. Without it the
#                       script does cross-validation only and never touches
#                       the holdout rows.
#
# Model choices (target, feature set, lambda) are made by 5-fold grouped CV on
# the development listings, using the fold assignments saved in the table.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(glmnet)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript ridge_baseline.R <feature_table.csv> <output_dir> [holdout]")
data_path   <- args[1]
out_dir     <- args[2]
run_holdout <- length(args) >= 3 && args[3] == "holdout"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------- data ------
dat <- read_csv(data_path, show_col_types = FALSE,
                col_types = cols(listing_id = col_character(),
                                 snapshot_date = col_character(),
                                 checkin_month = col_character()))

development <- dat %>% filter(split == "train")
holdout     <- dat %>% filter(split == "test")
stopifnot(all(development$cv_fold %in% 1:5),
          !any(development$listing_id %in% holdout$listing_id))

# ------------------------------------------------------------ features ------
# Continuous predictors: imputed with the training median and standardized.
cont_base <- c("stay_nights", "latitude", "longitude", "accommodates", "bedrooms",
               "beds", "number_of_reviews", "review_scores_rating",
               "host_listings_count", "reviews_per_month", "bathrooms",
               "host_tenure_years")
# 0/1 predictors: imputed with the training mode, left on the 0/1 scale.
flag_base <- c("amenity_wifi", "amenity_kitchen", "amenity_washer", "amenity_dryer",
               "amenity_air_conditioning", "amenity_free_parking",
               "amenity_workspace", "amenity_heating", "has_reviews", "shared_bath")
cat_base  <- c("neighborhood", "room_type", "property_type", "superhost")

cont_time <- "lead_days"
cat_time  <- c("snapshot_date", "checkin_month")

# Right-skewed counts enter on the log(1 + x) scale. This is a fixed
# transformation, so nothing is learned from the data here.
log_vars <- c("stay_nights", "number_of_reviews", "host_listings_count",
              "reviews_per_month", "lead_days")

feature_sets <- list(
  base = list(cont = cont_base, flag = flag_base, cat = cat_base),
  time = list(cont = c(cont_base, cont_time), flag = flag_base,
              cat = c(cat_base, cat_time))
)

min_level_n <- 10   # categories with fewer training rows are merged into "Other"

# ------------------------------------------------------- preprocessing ------
# fit_prep() learns every data-dependent step from the training rows only.
fit_prep <- function(train, fs) {
  cont <- train[fs$cont]
  for (v in intersect(log_vars, fs$cont)) cont[[v]] <- log1p(cont[[v]])
  med  <- sapply(cont, median, na.rm = TRUE)
  has_na <- names(which(sapply(cont, anyNA)))          # get a missing indicator
  filled <- cont
  for (v in names(filled)) filled[[v]][is.na(filled[[v]])] <- med[[v]]
  flag_mode <- sapply(train[fs$flag], function(x) as.numeric(mean(x, na.rm = TRUE) >= 0.5))
  levels_kept <- lapply(train[fs$cat], function(x) {
    x[is.na(x)] <- "Missing"
    tab <- table(x)
    names(tab)[tab >= min_level_n]
  })
  list(fs = fs, med = med, has_na = has_na,
       center = sapply(filled, mean), scale = sapply(filled, sd),
       flag_mode = flag_mode, levels_kept = levels_kept)
}

# apply_prep() turns any rows into the design matrix defined by fit_prep().
apply_prep <- function(df, p) {
  fs <- p$fs
  cont <- df[fs$cont]
  for (v in intersect(log_vars, fs$cont)) cont[[v]] <- log1p(cont[[v]])
  miss <- lapply(p$has_na, function(v) as.numeric(is.na(cont[[v]])))
  names(miss) <- paste0(p$has_na, "_missing")
  for (v in names(cont)) {
    cont[[v]][is.na(cont[[v]])] <- p$med[[v]]
    cont[[v]] <- (cont[[v]] - p$center[[v]]) / p$scale[[v]]
  }
  flags <- df[fs$flag]
  for (v in names(flags)) flags[[v]][is.na(flags[[v]])] <- p$flag_mode[[v]]
  dummies <- lapply(fs$cat, function(v) {
    x <- df[[v]]
    x[is.na(x)] <- "Missing"
    x[!x %in% p$levels_kept[[v]]] <- "Other"
    lev <- p$levels_kept[[v]]
    m <- sapply(lev, function(l) as.numeric(x == l))
    m <- matrix(m, nrow = nrow(df), dimnames = list(NULL, paste0(v, ": ", lev)))
    m[, -1, drop = FALSE]     # first kept level is the reference; "Other" is all zeros too
  })
  as.matrix(cbind(as.data.frame(cont), as.data.frame(miss), as.data.frame(flags),
                  do.call(cbind, dummies)))
}

# ------------------------------------------------------------- helpers ------
to_target   <- function(price, target) if (target == "log") log(price) else price
from_target <- function(pred,  target) if (target == "log") exp(pred)  else pred
mae <- function(obs, pred) mean(abs(obs - pred))

# glmnet's lambda scale depends on the scale of y, so the grid is anchored to
# the standard deviation of the target.
lambda_grid <- function(y) sd(y) * 10^seq(1, -6, length.out = 60)

# ---------------------------------------------------- cross-validation ------
cv_one_spec <- function(target, fs_name) {
  fs   <- feature_sets[[fs_name]]
  grid <- lambda_grid(to_target(development$price_usd, target))
  fold_mae <- sapply(1:5, function(k) {
    tr <- development %>% filter(cv_fold != k)
    va <- development %>% filter(cv_fold == k)
    p  <- fit_prep(tr, fs)
    fit <- glmnet(apply_prep(tr, p), to_target(tr$price_usd, target),
                  alpha = 0, lambda = grid, standardize = FALSE)
    pred <- from_target(predict(fit, apply_prep(va, p), s = grid), target)
    apply(pred, 2, function(col) mae(va$price_usd, col))
  })                                   # rows = lambda, columns = fold
  best <- which.min(rowMeans(fold_mae))
  tibble(target = target, feature_set = fs_name, lambda = grid[best],
         cv_mae = mean(fold_mae[best, ]), cv_mae_sd = sd(fold_mae[best, ]))
}

specs <- expand_grid(target = c("log", "raw"), feature_set = c("time", "base"))
cv_results <- bind_rows(Map(cv_one_spec, specs$target, specs$feature_set)) %>%
  arrange(cv_mae)

# Median baseline under the same folds, for reference.
baseline_cv <- sapply(1:5, function(k) {
  tr <- development %>% filter(cv_fold != k)
  va <- development %>% filter(cv_fold == k)
  mae(va$price_usd, median(tr$price_usd))
})

cat("\nCross-validated MAE in USD (development listings only)\n")
print(as.data.frame(cv_results %>% mutate(across(where(is.numeric), ~ signif(.x, 5)))))
cat(sprintf("Median baseline CV MAE: %.2f\n", mean(baseline_cv)))
write_csv(cv_results %>% mutate(across(c(cv_mae, cv_mae_sd), ~ round(.x, 2))),
          file.path(out_dir, "ridge_cv_target_and_feature_set.csv"))

# ------------------------------------------- final model on development ------
best <- cv_results %>% slice(1)
fs   <- feature_sets[[best$feature_set]]
prep <- fit_prep(development, fs)
final_fit <- glmnet(apply_prep(development, prep),
                    to_target(development$price_usd, best$target),
                    alpha = 0, lambda = lambda_grid(to_target(development$price_usd, best$target)),
                    standardize = FALSE)

# Coefficients: continuous predictors are per 1 SD, flags and categories are
# versus 0 / the reference level. With a log target, exp(coef) - 1 is the
# approximate percentage difference in price.
coefs <- as.matrix(coef(final_fit, s = best$lambda))
coef_table <- tibble(term = rownames(coefs), coefficient = as.numeric(coefs)) %>%
  filter(term != "(Intercept)") %>%
  arrange(desc(abs(coefficient)))
if (best$target == "log") {
  coef_table <- coef_table %>% mutate(pct_price_change = round(100 * (exp(coefficient) - 1), 1))
}
coef_table <- coef_table %>% mutate(coefficient = round(coefficient, 4))
write_csv(coef_table, file.path(out_dir, "ridge_coefficients.csv"))
write_csv(tibble(model = "Ridge", target = best$target, feature_set = best$feature_set,
                 lambda = signif(best$lambda, 4), predictors = nrow(coef_table),
                 rare_level_threshold = min_level_n,
                 tuning = "60 lambda values x 5 grouped folds"),
          file.path(out_dir, "ridge_final_specification.csv"))
cat(sprintf("\nSelected: %s target, %s features, lambda = %.4g, %d predictors\n",
            best$target, best$feature_set, best$lambda, nrow(coef_table)))
cat("Largest coefficients:\n")
print(as.data.frame(head(coef_table, 12)))

# ------------------------------------------------------------- holdout ------
if (!run_holdout) {
  cat("\nHoldout not evaluated. Re-run with 'holdout' as the third argument for the final run.\n")
} else {
  pred <- as.numeric(from_target(predict(final_fit, apply_prep(holdout, prep), s = best$lambda),
                                 best$target))
  scored <- holdout %>%
    mutate(pred_ridge = pred, abs_err = abs(price_usd - pred),
           stay_band = case_when(stay_nights == 1  ~ "1 night",
                                 stay_nights <= 7  ~ "2-7 nights",
                                 stay_nights <= 27 ~ "8-27 nights",
                                 stay_nights <= 31 ~ "28-31 nights (monthly)",
                                 stay_nights <= 89 ~ "32-89 nights",
                                 TRUE              ~ "90+ nights"))
  short <- scored %>% filter(short_stay == 1)
  base_pred <- median(development$price_usd)
  r2 <- function(obs, p) 1 - sum((obs - p)^2) / sum((obs - mean(obs))^2)
  metrics <- function(name, obs, p, obs_s, p_s, cv, cv_sd) tibble(
    model = name, cv_mae = round(cv, 2), cv_mae_sd = round(cv_sd, 2),
    holdout_mae = round(mae(obs, p), 2), holdout_rmse = round(sqrt(mean((obs - p)^2)), 2),
    holdout_medae = round(median(abs(obs - p)), 2),
    holdout_mae_short = round(mae(obs_s, p_s), 2),
    holdout_rmse_short = round(sqrt(mean((obs_s - p_s)^2)), 2),
    holdout_r2 = round(r2(obs, p), 2))
  comparison <- bind_rows(
    metrics("Ridge", scored$price_usd, scored$pred_ridge, short$price_usd, short$pred_ridge,
            best$cv_mae, best$cv_mae_sd),
    metrics("Median baseline", scored$price_usd, rep(base_pred, nrow(scored)),
            short$price_usd, rep(base_pred, nrow(short)), mean(baseline_cv), NA))
  write_csv(comparison, file.path(out_dir, "ridge_model_comparison.csv"))

  by_group <- bind_rows(
    scored %>% group_by(level = neighborhood) %>% summarise(n = n(), median_price = median(price_usd), ridge_mae = mean(abs_err)) %>% mutate(group_by = "neighborhood"),
    scored %>% group_by(level = room_type)    %>% summarise(n = n(), median_price = median(price_usd), ridge_mae = mean(abs_err)) %>% mutate(group_by = "room_type"),
    scored %>% group_by(level = snapshot_date) %>% summarise(n = n(), median_price = median(price_usd), ridge_mae = mean(abs_err)) %>% mutate(group_by = "snapshot_date"),
    scored %>% group_by(level = stay_band)    %>% summarise(n = n(), median_price = median(price_usd), ridge_mae = mean(abs_err)) %>% mutate(group_by = "stay_band")
  ) %>% select(group_by, level, n, median_price, ridge_mae) %>%
    mutate(across(c(median_price, ridge_mae), ~ round(.x, 2)))
  write_csv(by_group, file.path(out_dir, "ridge_holdout_mae_by_group.csv"))
  write_csv(scored %>% select(listing_id, snapshot_date, price_usd, pred_ridge),
            file.path(out_dir, "ridge_holdout_predictions.csv"))

  cat("\nHoldout results\n")
  print(as.data.frame(comparison))
}
