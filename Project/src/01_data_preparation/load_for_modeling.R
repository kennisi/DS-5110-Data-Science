# Load the modeling table and check it against the saved listing-level split.
# Run from the Project folder: source("src/01_data_preparation/load_for_modeling.R")
model_data <- read.csv("data/processed/modeling_data.csv", colClasses = c(
  listing_id = "character", snapshot_date = "character", checkin_month = "character"
), na.strings = "")
listing_split <- read.csv("data/processed/listing_split.csv",
                          colClasses = c(listing_id = "character"), na.strings = "")
manifest <- read.csv("data/processed/feature_manifest.csv")
base_features <- manifest$field[manifest$role == "base_predictor"]
time_features <- manifest$field[manifest$role == "time_predictor"]
development <- model_data[model_data$split == "train", ]
holdout <- model_data[model_data$split == "test", ]
idx <- match(model_data$listing_id, listing_split$listing_id)
stopifnot(!anyDuplicated(listing_split$listing_id), !anyNA(idx),
          identical(model_data$split, listing_split$split[idx]),
          identical(model_data$cv_fold, listing_split$cv_fold[idx]),
          !any(development$listing_id %in% holdout$listing_id),
          all(development$cv_fold %in% 1:5), all(is.na(holdout$cv_fold)))
