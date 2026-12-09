# Build the modeling table, the fixed listing-level split and the audit tables
# from the two Inside Airbnb Boston snapshots (June 15 and September 19, 2026).
#
# Usage (from the Project folder):
#   Rscript src/01_data_preparation/prepare_data.R \
#     data/raw/boston_listings_2026-06-15.csv.gz \
#     data/raw/boston_listings_2026-09-19.csv.gz data/processed
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: Rscript prepare_data.R <june_snapshot> <september_snapshot> <output_dir>")
out <- args[3]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
save_csv <- function(x, name) write.csv(x, file.path(out, name), row.names = FALSE, na = "")
read_snapshot <- function(path) {
  input <- if (endsWith(path, ".gz")) gzfile(path, "rt") else
    file(path, "rt")
  on.exit(close(input))
  x <- read.csv(input, colClasses = "character", check.names = FALSE,
                na.strings = "", strip.white = TRUE, encoding = "UTF-8")
  snapshot <- unique(substr(x$scrape_id, 1L, 8L))
  stopifnot(length(snapshot) == 1L, snapshot %in% c("20260615", "20260919"))
  list(raw = x, date = format(as.Date(snapshot, "%Y%m%d")), file = basename(path))
}
number <- function(x) {
  v <- suppressWarnings(as.numeric(gsub("[$,%]", "", x)))
  v[!is.finite(v)] <- NA_real_
  v
}
missing <- function(x) is.na(x) | trimws(x) == ""
snapshot_data <- lapply(args[1:2], read_snapshot)
stopifnot(length(unique(vapply(snapshot_data, function(x) x$date, ""))) == 2L)
audit <- lapply(snapshot_data, function(s) {
  x <- s$raw
  p <- number(x$price)
  ok <- !is.na(p) & p > 0 & !missing(x$id)
  quoted <- number(x$price_quote_price_per_night)
  stopifnot(all(p[ok & !is.na(quoted)] == quoted[ok & !is.na(quoted)]))
  data.frame(snapshot_date = s$date, source_file = s$file, raw_rows = nrow(x),
             raw_columns = ncol(x), missing_or_unparseable_price = sum(is.na(p)),
             nonpositive_price = sum(p <= 0, na.rm = TRUE),
             missing_id_with_positive_price = sum(!is.na(p) & p > 0 & missing(x$id)),
             priced_rows = sum(ok), missing_nightly_quote_with_price = sum(ok & is.na(quoted)))
})
audit <- do.call(rbind, audit)
save_csv(audit, "snapshot_audit.csv")
raw_missing <- do.call(rbind, lapply(snapshot_data, function(s) {
  counts <- vapply(s$raw, function(x) sum(missing(x)), integer(1))
  data.frame(snapshot_date = s$date, field = names(counts), rows = nrow(s$raw),
             missing = unname(counts), missing_pct = round(100 * counts / nrow(s$raw), 4),
             row.names = NULL)
}))
save_csv(raw_missing, "raw_missingness.csv")

numeric_fields <- c("latitude", "longitude", "accommodates", "bedrooms", "beds",
                    "number_of_reviews", "review_scores_rating", "host_listings_count",
                    "reviews_per_month")
category_fields <- c("neighborhood", "room_type", "property_type", "superhost")
amenity_patterns <- c(wifi = "\\bwi-?fi\\b", kitchen = "^kitchen$", washer = "\\bwasher\\b",
                      dryer = "^(?!.*hair).*\\bdryer\\b", air_conditioning = "\\bair conditioning\\b",
                      free_parking = "^free (street |residential )?parking\\b",
                      workspace = "\\bdedicated workspace\\b", heating = "\\bheating\\b")
# The dryer pattern excludes "hair dryer". Labels are extracted whole, respecting
# escaped quotes inside labels.
amenity_labels <- function(text) {
  pattern <- '"([^"\\\\]|\\\\.)*"'
  matches <- regmatches(text, gregexpr(pattern, text, perl = TRUE))
  lapply(matches, function(labels) tolower(substring(labels, 2L, nchar(labels) - 1L)))
}
clean <- function(s) {
  x <- s$raw
  p <- number(x$price)
  x <- x[!is.na(p) & p > 0 & !missing(x$id), , drop = FALSE]
  checkin <- as.Date(x$price_quote_checkin_date)
  checkout <- as.Date(x$price_quote_checkout_date)
  scraped <- as.Date(x$last_scraped)
  nights <- as.integer(checkout - checkin)
  nights[!is.na(nights) & nights <= 0L] <- NA_integer_
  lead <- as.integer(checkin - scraped)
  lead[!is.na(lead) & lead < 0L] <- NA_integer_
  baths <- number(x$bathrooms)
  label <- tolower(x$bathrooms_text)
  extracted <- ifelse(grepl("[0-9]", label), sub(
    "^[^0-9]*([0-9]+([.][0-9]+)?).*$", "\\1", label), NA_character_)
  fallback <- number(extracted)
  fallback[is.na(fallback) & grepl("half", label)] <- 0.5
  baths[is.na(baths)] <- fallback[is.na(baths)]
  result <- data.frame(listing_id = x$id, snapshot_date = s$date,
    price_usd = number(x$price), short_stay = as.integer(nights <= 7L),
    stay_nights = nights, neighborhood = x$neighbourhood_cleansed,
    room_type = x$room_type, property_type = x$property_type,
    superhost = x$host_is_superhost, bathrooms = baths,
    host_tenure_years = number(x$hosts_time_as_host_years) +
      number(x$hosts_time_as_host_months) / 12,
    checkin_month = format(checkin, "%m"), lead_days = lead)
  for (field in numeric_fields) result[[field]] <- number(x[[field]])
  # A listing without reviews has zero reviews per month, not an unknown value.
  no_reviews <- !is.na(result$number_of_reviews) & result$number_of_reviews == 0
  result$reviews_per_month[no_reviews & is.na(result$reviews_per_month)] <- 0
  result$has_reviews <- as.integer(!is.na(result$number_of_reviews) & result$number_of_reviews > 0)
  # Shared bathroom flag from the bathroom description; missing text stays missing.
  result$shared_bath <- ifelse(is.na(label), NA_integer_, as.integer(grepl("shared", label)))
  labels <- amenity_labels(x$amenities)
  for (feature in names(amenity_patterns)) {
    pattern <- amenity_patterns[[feature]]
    flag <- vapply(labels, function(items) as.integer(any(grepl(pattern, items, perl = TRUE))),
                   integer(1))
    flag[missing(x$amenities)] <- NA_integer_
    result[[paste0("amenity_", feature)]] <- flag
  }
  result
}
model <- do.call(rbind, lapply(snapshot_data, clean))
stopifnot(!anyDuplicated(model[c("listing_id", "snapshot_date")]),
          sum(audit$priced_rows) == nrow(model))
ids <- sort(unique(model$listing_id), method = "radix")
set.seed(5330, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
ids <- sample(ids)
n_test <- ceiling(0.20 * length(ids))
fold <- c(rep(NA_integer_, n_test), rep(1:5, length.out = length(ids) - n_test))
split <- data.frame(listing_id = ids, split = ifelse(is.na(fold), "test", "train"),
                    cv_fold = fold)
idx <- match(model$listing_id, split$listing_id)
model$split <- split$split[idx]
model$cv_fold <- split$cv_fold[idx]
base_fields <- c("stay_nights", category_fields, numeric_fields, "bathrooms", "host_tenure_years",
                 paste0("amenity_", names(amenity_patterns)), "has_reviews", "shared_bath")
time_fields <- c("snapshot_date", "checkin_month", "lead_days")
meta_fields <- c("listing_id", "split", "cv_fold", "short_stay")
columns <- c(meta_fields, "price_usd", base_fields, time_fields)
model <- model[order(model$snapshot_date, model$listing_id), columns]
save_csv(model, "modeling_data.csv")
save_csv(split[order(split$listing_id), ], "listing_split.csv")
save_csv(data.frame(field = c(meta_fields, "price_usd", base_fields, time_fields),
   role = rep(c("metadata_only", "target", "base_predictor", "time_predictor"),
              c(length(meta_fields), 1, length(base_fields), length(time_fields)))),
   "feature_manifest.csv")
audit_missing <- function(data, scope) do.call(rbind, lapply(
  split(data, data$snapshot_date), function(x) {
    counts <- vapply(x[c("price_usd", base_fields, time_fields)], function(col) sum(missing(col)),
                     integer(1))
    data.frame(snapshot_date = x$snapshot_date[1], scope = scope, field = names(counts),
               rows = nrow(x), missing = unname(counts),
               missing_pct = round(100 * counts / nrow(x), 4), row.names = NULL)
  }))
save_csv(rbind(audit_missing(model, "all_priced"),
               audit_missing(model[model$split == "train", ], "train")), "model_missingness.csv")
label <- ifelse(model$split == "test", "test", paste0("train_", model$cv_fold))
summary <- do.call(rbind, lapply(split(model, label), function(x) data.frame(
  split = x$split[1], cv_fold = x$cv_fold[1], rows = nrow(x),
  listings = length(unique(x$listing_id)), short_stay_rows = sum(x$short_stay == 1, na.rm = TRUE))))
save_csv(summary, "split_summary.csv")
print(audit)
print(summary)



