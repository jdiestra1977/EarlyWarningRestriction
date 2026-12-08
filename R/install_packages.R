#!/usr/bin/env Rscript
# One-time setup: install the packages the figure-building code needs.
#   Rscript R/install_packages.R

pkgs <- c("readr", "dplyr", "purrr", "tibble", "ggplot2", "patchwork", "arrow", "tidyr")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  message("All required packages already installed.")
}
