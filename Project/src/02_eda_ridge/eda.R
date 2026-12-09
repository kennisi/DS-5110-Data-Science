# Exploratory analysis for Boston Airbnb nightly prices
#
# Usage: Rscript eda.R <feature_table.csv> <tree_model_comparison.csv> <ridge_model_comparison.csv> <output_dir>
#
# All exploratory figures use development listings only (split == "train").
# The model comparison figure uses the reported holdout metrics.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) stop("Usage: Rscript eda.R <feature_table.csv> <tree_model_comparison.csv> <ridge_model_comparison.csv> <output_dir>")
out_dir <- args[4]
fig_dir <- file.path(out_dir, "figures")
tab_dir <- file.path(out_dir, "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

dat <- read_csv(args[1], show_col_types = FALSE,
                col_types = cols(listing_id = col_character(),
                                 snapshot_date = col_character(),
                                 checkin_month = col_character()))

band_levels <- c("1 night", "2-7 nights", "8-27 nights", "28-31 nights\n(monthly)",
                 "32-89 nights", "90+ nights")
dev <- dat %>%
  filter(split == "train") %>%
  mutate(stay_band = case_when(stay_nights == 1  ~ band_levels[1],
                               stay_nights <= 7  ~ band_levels[2],
                               stay_nights <= 27 ~ band_levels[3],
                               stay_nights <= 31 ~ band_levels[4],
                               stay_nights <= 89 ~ band_levels[5],
                               TRUE              ~ band_levels[6]),
         stay_band = factor(stay_band, levels = band_levels),
         snapshot = if_else(snapshot_date == "2026-06-15", "June 15", "September 19"))
short <- dev %>% filter(short_stay == 1)

blue   <- "#257de0"
orange <- "#f47230"
ink    <- "#191919"
muted  <- "#666666"
theme_set(
  theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(),
          panel.grid.major = element_line(colour = "#e6e6e6", linewidth = 0.4),
          axis.title = element_text(colour = muted),
          axis.text = element_text(colour = ink),
          plot.title = element_text(colour = ink, size = 13),
          plot.subtitle = element_text(colour = muted, size = 10.5),
          plot.title.position = "plot",
          legend.position = "top", legend.justification = "left")
)
save_fig <- function(name, width = 7, height = 4.5) {
  ggsave(file.path(fig_dir, name), width = width, height = height, dpi = 200, bg = "white")
}
dollar <- function(x) paste0("$", format(x, big.mark = ",", trim = TRUE))
price_breaks <- c(10, 30, 100, 300, 1000, 3000)

# ------------------------------------------------- 1. price distribution ----
dev %>%
  transmute(`Nightly price (USD)` = price_usd, `log10 of nightly price` = log10(price_usd)) %>%
  pivot_longer(everything(), names_to = "scale", values_to = "value") %>%
  mutate(scale = factor(scale, levels = c("Nightly price (USD)", "log10 of nightly price"))) %>%
  ggplot(aes(value)) +
  geom_histogram(bins = 50, fill = blue, colour = "white", linewidth = 0.2) +
  facet_wrap(~ scale, scales = "free") +
  labs(title = "Nightly prices are strongly right-skewed; the log scale is close to symmetric",
       subtitle = paste0(format(nrow(dev), big.mark = ","), " development observations"),
       x = NULL, y = "Observations")
save_fig("fig1_price_distribution.png", 8, 3.8)

# ---------------------------------------------- 2. price by stay length ----
band_n <- dev %>% count(stay_band) %>%
  mutate(label = paste0("n = ", format(n, big.mark = ",", trim = TRUE)))
ggplot(dev, aes(stay_band, price_usd)) +
  geom_boxplot(fill = "#cce3fd", colour = blue, outlier.size = 0.6, outlier.alpha = 0.35, width = 0.6) +
  geom_text(data = band_n, aes(y = 6, label = label), colour = muted, size = 3.2) +
  scale_y_log10(breaks = price_breaks, labels = dollar(price_breaks)) +
  labs(title = "Longer quoted stays have much lower nightly prices",
       subtitle = "Development observations, log scale. Box = middle 50%, line = median",
       x = "Quoted stay length", y = "Nightly price")
save_fig("fig2_price_by_stay_length.png", 8, 4.6)

# ------------------------------------------------- 3. price by room type ----
room_n <- short %>% count(room_type) %>%
  mutate(label = paste0("n = ", format(n, big.mark = ",", trim = TRUE)))
ggplot(short, aes(reorder(room_type, price_usd, median), price_usd)) +
  geom_boxplot(fill = "#cce3fd", colour = blue, outlier.size = 0.6, outlier.alpha = 0.35, width = 0.55) +
  geom_text(data = room_n, aes(room_type, 15, label = label), colour = muted, size = 3.2) +
  scale_y_log10(breaks = price_breaks, labels = dollar(price_breaks)) +
  labs(title = "Entire homes and hotel rooms are priced well above private rooms",
       subtitle = "Short stays (7 nights or fewer), development observations, log scale",
       x = NULL, y = "Nightly price")
save_fig("fig3_price_by_room_type.png", 7, 4.4)

# ---------------------------------------------- 4. price by neighborhood ----
nb <- short %>% group_by(neighborhood) %>%
  summarise(n = n(), median_price = median(price_usd), .groups = "drop") %>%
  filter(n >= 20)
ggplot(nb, aes(median_price, reorder(neighborhood, median_price))) +
  geom_col(fill = blue, width = 0.65) +
  geom_text(aes(label = paste0(dollar(round(median_price)), "  (n = ", n, ")")),
            hjust = -0.05, colour = ink, size = 3.1) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.28)), labels = function(x) dollar(x)) +
  labs(title = "Median short-stay price ranges from about $230 to $620 across neighborhoods",
       subtitle = "Short stays, development observations. Neighborhoods with at least 20 observations",
       x = "Median nightly price", y = NULL) +
  theme(panel.grid.major.y = element_blank())
save_fig("fig4_price_by_neighborhood.png", 7.5, 6)
write_csv(nb %>% arrange(desc(median_price)), file.path(tab_dir, "eda_neighborhood_short_stay_price.csv"))

# -------------------------------------------- 5. price by guest capacity ----
cap <- short %>% filter(accommodates <= 10) %>% group_by(accommodates) %>%
  summarise(n = n(), q25 = quantile(price_usd, 0.25), median_price = median(price_usd),
            q75 = quantile(price_usd, 0.75), .groups = "drop")
ggplot(cap, aes(accommodates, median_price)) +
  geom_ribbon(aes(ymin = q25, ymax = q75), fill = "#cce3fd") +
  geom_line(colour = blue, linewidth = 0.8) +
  geom_point(colour = blue, size = 2.4) +
  scale_x_continuous(breaks = 1:10) +
  scale_y_continuous(labels = function(x) dollar(x), limits = c(0, NA)) +
  labs(title = "Price rises steadily with guest capacity",
       subtitle = "Short stays with up to 10 guests, development observations. Line = median, band = middle 50%",
       x = "Guests accommodated", y = "Nightly price")
save_fig("fig5_price_by_capacity.png", 7, 4.2)

# ---------------------------------------------------------- 6. missingness ----
miss <- dev %>% group_by(snapshot) %>%
  summarise(across(c(bedrooms, beds, review_scores_rating, bathrooms, shared_bath,
                     superhost, host_listings_count, host_tenure_years, lead_days),
                   ~ 100 * mean(is.na(.x))), .groups = "drop") %>%
  pivot_longer(-snapshot, names_to = "field", values_to = "missing_pct") %>%
  mutate(field = recode(field, bedrooms = "Bedrooms", beds = "Beds",
                        review_scores_rating = "Review rating", bathrooms = "Bathrooms",
                        shared_bath = "Shared bathroom flag", superhost = "Superhost",
                        host_listings_count = "Host listing count",
                        host_tenure_years = "Host tenure", lead_days = "Lead days"))
write_csv(miss %>% mutate(missing_pct = round(missing_pct, 2)) %>%
            pivot_wider(names_from = snapshot, values_from = missing_pct),
          file.path(tab_dir, "eda_missingness_by_snapshot.csv"))
miss %>% group_by(field) %>% filter(max(missing_pct) >= 0.5) %>% ungroup() %>%
  mutate(snapshot = factor(snapshot, levels = c("September 19", "June 15"))) %>%
  ggplot(aes(missing_pct, reorder(field, missing_pct, max), fill = snapshot)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.7) +
  geom_text(aes(label = paste0(round(missing_pct, 1), "%")),
            position = position_dodge(width = 0.75), hjust = -0.15, colour = ink, size = 3.1) +
  scale_fill_manual(values = c("June 15" = blue, "September 19" = orange), name = NULL,
                    breaks = c("June 15", "September 19")) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)), labels = function(x) paste0(x, "%")) +
  labs(title = "Missing values differ by snapshot: bedrooms are missing only in June",
       subtitle = "Share of development observations with a missing value",
       x = "Missing", y = NULL) +
  theme(panel.grid.major.y = element_blank())
save_fig("fig6_missingness_by_snapshot.png", 7.5, 3.8)

# ------------------------------------------- 7. within-listing price change ----
pairs <- dev %>%
  select(listing_id, snapshot, price_usd, stay_band, short_stay) %>%
  pivot_wider(names_from = snapshot, values_from = c(price_usd, stay_band, short_stay)) %>%
  filter(!is.na(`price_usd_June 15`), !is.na(`price_usd_September 19`)) %>%
  mutate(pct_change = 100 * (`price_usd_September 19` / `price_usd_June 15` - 1),
         comparison = case_when(
           `short_stay_June 15` == 1 & `short_stay_September 19` == 1 ~ "Short stay in both",
           `short_stay_June 15` == 0 & `short_stay_September 19` == 0 ~ "Long stay in both",
           TRUE ~ "Stay type changed"))
change_summary <- bind_rows(pairs %>% mutate(comparison = "All listings in both snapshots"), pairs) %>%
  group_by(comparison) %>%
  summarise(listings = n(), median_pct_change = round(median(pct_change), 1),
            q25_pct_change = round(quantile(pct_change, 0.25), 1),
            q75_pct_change = round(quantile(pct_change, 0.75), 1),
            share_down_over_10pct = round(100 * mean(pct_change < -10), 1),
            share_up_over_10pct = round(100 * mean(pct_change > 10), 1), .groups = "drop") %>%
  arrange(desc(listings))
write_csv(change_summary, file.path(tab_dir, "eda_within_listing_price_change.csv"))

same_short <- pairs %>% filter(comparison == "Short stay in both")
med_change <- median(same_short$pct_change)
same_short %>%
  mutate(shown = pmin(pmax(pct_change, -80), 150)) %>%
  ggplot(aes(shown)) +
  geom_histogram(binwidth = 10, boundary = 0, fill = blue, colour = "white", linewidth = 0.2) +
  geom_vline(xintercept = med_change, colour = ink, linetype = "dashed", linewidth = 0.5) +
  annotate("text", x = med_change + 4, y = Inf, vjust = 1.6, hjust = 0, colour = ink, size = 3.4,
           label = paste0("Median ", round(med_change, 1), "%")) +
  scale_x_continuous(breaks = seq(-80, 150, 20), labels = function(x) paste0(x, "%")) +
  labs(title = "The same listing was usually quoted lower in September than in June",
       subtitle = paste0(format(nrow(same_short), big.mark = ","),
                         " development listings with a short-stay quote in both snapshots.\n",
                         "Changes beyond -80% or +150% are shown in the end bars"),
       x = "Change in nightly price, June 15 to September 19", y = "Listings")
save_fig("fig7_within_listing_price_change.png", 8, 4.2)

# ------------------------------------------------------ 8. price summary ----
dev %>% mutate(stay_type = if_else(short_stay == 1, "Short stay (1-7 nights)", "Long stay (8+ nights)")) %>%
  group_by(snapshot, stay_type) %>%
  summarise(observations = n(), listings = n_distinct(listing_id),
            q25 = round(quantile(price_usd, 0.25), 2), median = round(median(price_usd), 2),
            mean = round(mean(price_usd), 2), q75 = round(quantile(price_usd, 0.75), 2),
            max = max(price_usd), .groups = "drop") %>%
  write_csv(file.path(tab_dir, "eda_price_summary.csv"))

# --------------------------------------------------- 9. model comparison ----
models <- bind_rows(read_csv(args[2], show_col_types = FALSE),
                    read_csv(args[3], show_col_types = FALSE)) %>%
  distinct(model, .keep_all = TRUE) %>%
  arrange(holdout_mae)
write_csv(models, file.path(tab_dir, "model_comparison_all.csv"))
ggplot(models, aes(holdout_mae, reorder(model, -holdout_mae))) +
  geom_col(fill = blue, width = 0.6) +
  geom_text(aes(label = paste0("$", formatC(holdout_mae, format = "f", digits = 2))),
            hjust = -0.15, colour = ink, size = 3.6) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.14)), labels = function(x) dollar(x)) +
  labs(title = "CatBoost has the lowest error on unseen listings",
       subtitle = "Mean absolute error on the 831 held-out listings (1,421 observations)",
       x = "Holdout MAE (USD per night)", y = NULL) +
  theme(panel.grid.major.y = element_blank())
save_fig("fig8_model_comparison.png", 7, 3)

cat("Within-listing price change\n")
print(as.data.frame(change_summary))
cat("\nModel comparison\n")
print(as.data.frame(models %>% select(model, cv_mae, holdout_mae, holdout_rmse, holdout_medae, holdout_r2)))
