# Readers for the tidy tables written by the Python hubsim package
# (src/hubsim/io.py). File names encode scenario + baseline distribution +
# restriction mechanism -- see the main README's "Output format" section.

#' Read one scenario's per-episode summary table.
#' `suffix` (added 2026-10-08) is the extra filename part the Python side
#' adds for non-default network parameters, e.g. "_kb11.5_kr2.4" -- see
#' sweep.py's _output_stem(). Leave it "" for the original runs.
read_summary <- function(scenario,
                          baseline_distribution = "exponential",
                          restriction_mechanism = "rewire",
                          data_dir = "data/processed",
                          suffix = "") {
  path <- file.path(
    data_dir,
    sprintf("%s_%s_%s%s_summary.csv", scenario, baseline_distribution, restriction_mechanism, suffix)
  )
  readr::read_csv(path, show_col_types = FALSE)
}

#' Read one scenario's per-(episode, day) time series table.
read_timeseries <- function(scenario,
                             baseline_distribution = "exponential",
                             restriction_mechanism = "rewire",
                             data_dir = "data/processed",
                             suffix = "") {
  path <- file.path(
    data_dir,
    sprintf("%s_%s_%s%s_timeseries.parquet", scenario, baseline_distribution, restriction_mechanism, suffix)
  )
  arrow::read_parquet(path)
}
