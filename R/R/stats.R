# Statistics matching the manuscript's "Epidemiological objectives"
# subsection, plus the reference points ("25%/50%/100% of hubs infected",
# "the maximum fraction of infected hubs") its Results section describes
# reading off Panel A of each figure to build Panel B/C from.
#
# Percent-change methodology (not fully specified in the manuscript):
# the manuscript defines percent change as
#     (average(current) - average(baseline)) / average(baseline) * 100
# i.e. average raw values across replicates first, then take one ratio --
# not the average of per-replicate ratios (which would be numerically
# unstable here, since a baseline "no restriction" replicate can itself
# go stochastically extinct with a near-zero duration/peak size near
# R0's threshold, blowing up a per-replicate ratio's denominator).
# For error bars, we bootstrap-resample the replicate index -- using the
# SAME resampled indices for both the baseline and treatment values --
# because within one replicate, the baseline (t1=0, t2=0) row and every
# other (t1, t2) row share the exact same underlying network realization
# (see hubsim's sweep.py design note), so this is a paired bootstrap, not
# an independent-samples one.

#' Bootstrap the percent-change point estimate and its standard error.
#'
#' @param baseline_values,treatment_values Numeric vectors, one value per
#'   replicate, in matching replicate order (paired).
bootstrap_percent_change <- function(baseline_values, treatment_values, n_boot = 2000, seed = 1) {
  stopifnot(length(baseline_values) == length(treatment_values))
  n <- length(treatment_values)
  point_estimate <- (mean(treatment_values) - mean(baseline_values)) / mean(baseline_values) * 100

  old_seed <- if (exists(".Random.seed", envir = .GlobalEnv)) .Random.seed else NULL
  set.seed(seed)
  boot_pct <- vapply(seq_len(n_boot), function(i) {
    idx <- sample.int(n, n, replace = TRUE)
    b <- mean(baseline_values[idx])
    t <- mean(treatment_values[idx])
    (t - b) / b * 100
  }, numeric(1))
  if (!is.null(old_seed)) assign(".Random.seed", old_seed, envir = .GlobalEnv)

  list(estimate = point_estimate, se = stats::sd(boot_pct))
}

#' For each (t1, t2, <condition_col>) group, bootstrap the percent change
#' of each column in `measures` relative to that group's own (t1=0, t2=0)
#' baseline (matched on replicate and `condition_col`).
#'
#' @param df A summary table (or a filtered subset of one).
#' @param condition_col "r0" for before/during_restriction, "beta" for
#'   after_restriction.
compute_percent_change <- function(df, condition_col, measures,
                                    n_boot = 2000, seed = 1) {
  baseline <- df[df$t1 == 0 & df$t2 == 0, c("replicate", condition_col, measures), drop = FALSE]
  baseline <- dplyr::rename_with(baseline, ~ paste0(.x, "_baseline"), dplyr::all_of(measures))

  treatment <- df[!(df$t1 == 0 & df$t2 == 0), ]
  joined <- dplyr::inner_join(treatment, baseline, by = c("replicate", condition_col))

  joined |>
    dplyr::group_by(dplyr::across(dplyr::all_of(c("t1", "t2", condition_col)))) |>
    dplyr::group_modify(function(sub, key) {
      purrr::map_dfr(measures, function(m) {
        bc <- bootstrap_percent_change(
          sub[[paste0(m, "_baseline")]], sub[[m]],
          n_boot = n_boot, seed = seed
        )
        tibble::tibble(measure = m, estimate = bc$estimate, se = bc$se)
      })
    }) |>
    dplyr::ungroup()
}

#' Mean of `value_col` across replicates, for each combination of
#' `group_cols` -- the "average fraction of hubs infected" curves.
average_by_grid <- function(df, value_col, group_cols) {
  df |>
    dplyr::group_by(dplyr::across(dplyr::all_of(group_cols))) |>
    dplyr::summarise(avg = mean(.data[[value_col]]), .groups = "drop")
}

#' For each t2, the smallest t1 at which the averaged curve first reaches
#' each threshold -- Figure 1's "25%/50%/100% of hubs infected" markers,
#' used to pick which t1 values Panels B/C are shown at.
hub_threshold_t1 <- function(avg_df, thresholds = c(0.25, 0.5, 1.0)) {
  avg_df <- dplyr::arrange(avg_df, t1)
  purrr::map_dfr(thresholds, function(thresh) {
    hit_idx <- which(avg_df$avg >= thresh)[1]
    tibble::tibble(
      threshold = thresh,
      t1 = if (is.na(hit_idx)) NA_real_ else avg_df$t1[hit_idx]
    )
  })
}

#' The t1 that maximizes the averaged curve -- Figure 2's "at the maximum
#' fraction of infected hubs" reference point, one per t2.
during_max_t1 <- function(avg_df) {
  avg_df |>
    dplyr::group_by(t2) |>
    dplyr::slice_max(order_by = avg, n = 1, with_ties = FALSE) |>
    dplyr::ungroup()
}

#' Wilson score confidence interval for a binomial proportion -- for
#' estimates that really are a sample proportion out of n independent
#' trials (e.g. "probability of a second wave" out of n_established
#' episodes), as opposed to the paired bootstrap used for percent-change
#' above. More reliable than the naive normal approximation when p is
#' near 0/1 or n is small, as in many cells of the restriction grid.
#' Vectorized: `successes` and `n` can be vectors.
wilson_ci <- function(successes, n, conf_level = 0.95) {
  z <- stats::qnorm(1 - (1 - conf_level) / 2)
  phat <- successes / n
  denom <- 1 + z^2 / n
  center <- (phat + z^2 / (2 * n)) / denom
  half_width <- z * sqrt(phat * (1 - phat) / n + z^2 / (4 * n^2)) / denom
  tibble::tibble(estimate = phat, lower = pmax(0, center - half_width), upper = pmin(1, center + half_width))
}

#' Rows where the epidemic actually "established" (final attack rate over
#' the whole episode >= min_attack_rate), matching Old_code/lockdownsHubs.py's
#' own filter (`if len(recover) >= sc: ... save`, sc = 0.05*N) -- except
#' applied here as a post-hoc R-side filter on data that already contains
#' every replicate, rather than discarding extinctions before saving (see
#' the main README's "Comparison against the recovered original code").
#' Unconditional and establishment-conditional statistics can both be
#' computed from the same underlying summary table this way.
filter_established <- function(df, n_nodes, min_attack_rate = 0.05) {
  dplyr::filter(df, epidemic_size / n_nodes >= min_attack_rate)
}
