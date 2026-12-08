# ============================================================================
# Does the trigger matter once we know the share infected at the start?
# (2026-10-12, answers review point 3 on Fig 4)
#
# Fig 4 shows that containment curves for all triggers nearly coincide
# when plotted against the share of the population infected when the
# restriction starts. This script tests that claim directly, on the main
# run, without binning:
#
#   Model A  contained ~ s(start share)                      start share only
#   Model B  contained ~ s(start share) + trigger            shifted curves
#   Model C  contained ~ s(start share) * trigger            separate curves
#
# where s() is a natural cubic spline (4 df) of log10(start share) and
# trigger is one of most connected, random acquaintance, random, whole
# population, calendar. One row = one large outbreak under one trigger
# setting (group size, threshold, delay, or calendar day) and one
# restriction length. Fitted separately for each R0 and for 30- and
# 60-day restrictions.
#
# Why no p-values: there are ~150,000 correlated rows per fit (the same
# outbreak appears under every setting), so any difference would be
# "significant". Instead we ask how much the trigger adds to PREDICTION,
# with 5-fold cross-validation in which each fold holds out whole
# outbreaks (a held-out outbreak is never seen in training under another
# setting). Three scores, Brier (mean squared error of the predicted
# probability) and AUC for each:
#   all rows          models A and B on every row
#   common range      models A, B, C on start shares that every trigger
#                     reaches (5th-95th percentile overlap). Model C is
#                     only fitted here: outside this range some triggers
#                     have almost all-contained or all-not-contained runs
#                     and their separate curves blow up (first run).
#   transition zone   rows of the common range where model A predicts
#                     5-95% containment. Most rows are trivially contained
#                     or not and would dilute any trigger effect.
# Effect size as a sideways shift: for each trigger, the start share at
# which predicted containment falls to 90% and to 50% (models B and C),
# and the largest ratio of these shares between triggers. A vertical gap
# at the same share exaggerates small shifts where the curve is steep.
#
# Only restrictions that actually started are included (trigger fired and
# the outbreak had not ended); the others have no start share.
#
# Output: printed tables and results/collapse_test_output.txt
# Run time: a few minutes (reads the main run once; 6 x 3 x 5 glm fits).
# Packages: dplyr, tidyr, purrr, tibble, arrow, splines (base R).
# 2026-10-12 fixes: spline basis precomputed as columns s1..s4 (the
# earlier version overrode ns() inside the formula, which broke
# predict()); AUC integer overflow; model C restricted to the common
# range; vertical spread replaced by the sideways shift.
# ============================================================================

# --- Setup ------------------------------------------------------------------
# Run from the repository root (the folder that contains pyproject.toml).
# In RStudio, set the working directory there first, or set REPO_ROOT below.
REPO_ROOT <- getwd()
if (!file.exists(file.path(REPO_ROOT, "pyproject.toml"))) {
  stop("Set the working directory to the repository root (the folder with pyproject.toml).")
}
setwd(REPO_ROOT)

library(dplyr)
library(tidyr)
library(purrr)
library(tibble)
library(splines)

source("R/trigger/trigger_helpers.R")   # read_trigger_run()

DATA_DIR <- "data/processed/trigger_v2"
MAIN_STEM <- "trigger_exponential_thin_n10000"
CONTAINMENT_THRESHOLD <- 0.10
T2_VALUES <- c(30, 60)
N_FOLDS <- 5
SPLINE_DF <- 4
SHARE_FLOOR <- 1e-4                     # one person in 10,000; calendar day 0 has share 0
set.seed(20261012)
# TOY_CHECK = TRUE runs everything below on small synthetic data in a few
# seconds (no files read, nothing saved), to check the code before the
# full run. In the toy data the trigger has no effect, so the gains should
# be about 0 and the ratios about 1. Then set FALSE and run again.
TOY_CHECK <- FALSE

# --- Data: one row per large outbreak x trigger setting x restriction length -
if (TOY_CHECK) {
  trigger_levels <- c("most_connected", "random_acquaintance", "random", "population", "calendar")
  rows <- tidyr::expand_grid(r0 = c(2, 3), t2 = c(30, 60), replicate = 1:200,
                             trigger = factor(trigger_levels, levels = trigger_levels), setting = 1:4) |>
    dplyr::mutate(
      x = stats::runif(dplyr::n(), -3.5, -0.5),
      start_share = 10^x,
      contained = stats::rbinom(dplyr::n(), 1, stats::plogis(-4 * (x + 1.4 + (t2 - 30) / 100)))
    ) |>
    dplyr::select(r0, replicate, trigger, t2, start_share, x, contained)
} else {
  run <- read_trigger_run(MAIN_STEM, DATA_DIR)

  large <- run$replicates |>
    dplyr::filter(large_outbreak) |>
    dplyr::select(r0, replicate, cf_attack_rate)

  rows <- run$triggers |>
    dplyr::mutate(t1 = as.numeric(t1)) |>
    dplyr::filter(!is.na(t1)) |>
    dplyr::inner_join(large, by = c("r0", "replicate")) |>
    dplyr::select(r0, replicate, trigger_type, strategy, group_fraction, threshold, delay, t1,
                  pop_frac_at_t1, cf_attack_rate) |>
    dplyr::cross_join(tibble::tibble(t2 = as.numeric(T2_VALUES))) |>
    dplyr::left_join(
      run$outcomes |>
        dplyr::mutate(t1 = as.numeric(t1), t2 = as.numeric(t2)) |>
        dplyr::select(r0, replicate, t1, t2, attack_rate),
      by = c("r0", "replicate", "t1", "t2")
    ) |>
    dplyr::mutate(
      # No restricted outcome = the restriction started after the outbreak
      # ended, so the unrestricted outcome applies (as in trigger_helpers.R).
      attack = dplyr::coalesce(attack_rate, cf_attack_rate),
      contained = as.integer(attack < CONTAINMENT_THRESHOLD),
      start_share = dplyr::coalesce(pop_frac_at_t1, 0),
      x = log10(pmax(start_share, SHARE_FLOOR)),
      trigger = factor(ifelse(trigger_type == "calendar", "calendar", strategy),
                       levels = c("most_connected", "random_acquaintance", "random", "population", "calendar"))
    ) |>
    dplyr::select(r0, replicate, trigger, t2, start_share, x, contained)
}

rows |> dplyr::count(r0, t2, trigger)

# --- Helpers -----------------------------------------------------------------
# The spline basis is computed once per fit, with knots fixed on that fit's
# full data, and stored as columns s1..s4. Every fold and every prediction
# uses the same basis, so models are compared on identical terms.
spline_terms <- paste0("s", seq_len(SPLINE_DF))
formulas <- list(
  A_start_share_only = stats::as.formula(paste("contained ~", paste(spline_terms, collapse = " + "))),
  B_plus_trigger     = stats::as.formula(paste("contained ~", paste(spline_terms, collapse = " + "), "+ trigger")),
  C_times_trigger    = stats::as.formula(paste("contained ~ (", paste(spline_terms, collapse = " + "), ") * trigger"))
)
LEVELS <- c(0.90, 0.50)                 # containment levels for the sideways shift
GRID_POINTS <- 400

add_spline <- function(data, knots, boundary) {
  basis <- splines::ns(data$x, knots = knots, Boundary.knots = boundary)
  colnames(basis) <- spline_terms
  dplyr::bind_cols(dplyr::select(data, -dplyr::any_of(spline_terms)),
                   tibble::as_tibble(unclass(basis)[, spline_terms, drop = FALSE]))
}

# AUC from ranks (Mann-Whitney). Counts as doubles: their product
# overflows R's integer limit with ~150,000 rows (first run gave NA).
auc <- function(p, y) {
  n1 <- as.numeric(sum(y == 1)); n0 <- as.numeric(sum(y == 0))
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(p)[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Separation (all-0 or all-1 regions) gives "fitted probabilities 0 or 1"
# warnings; the predictions are still valid for scoring.
fit_glm <- function(formula, data) {
  suppressWarnings(stats::glm(formula, family = stats::binomial(), data = data))
}

# Out-of-fold predictions for one model.
oof_predict <- function(formula, data) {
  pred <- numeric(nrow(data))
  for (k in seq_len(N_FOLDS)) {
    train <- data$fold != k
    fit <- fit_glm(formula, data[train, ])
    pred[!train] <- stats::predict(fit, newdata = data[!train, ], type = "response")
  }
  pred
}

score <- function(pred, y, model, subset) {
  tibble::tibble(subset = subset, model = model, n_rows = length(y), p_contained = mean(y),
                 brier = mean((pred - y)^2), auc = auc(pred, y))
}

# First start share (moving up the grid) at which a predicted curve falls
# below `level`, by linear interpolation in log share. Status says whether
# it crossed inside the common range, was already below the level at its
# lower edge, or never fell below it.
crossing_share <- function(x, p, level) {
  i <- which(p < level)
  if (length(i) == 0) return(list(share = NA_real_, status = "never below"))
  i <- i[1]
  if (i == 1) return(list(share = 10^x[1], status = "below at lower edge"))
  x_cross <- x[i - 1] + (level - p[i - 1]) * (x[i] - x[i - 1]) / (p[i] - p[i - 1])
  list(share = 10^x_cross, status = "crossed")
}

analyse <- function(data) {
  knots <- stats::quantile(data$x, probs = seq(0, 1, length.out = SPLINE_DF + 1)[-c(1, SPLINE_DF + 1)],
                           names = FALSE)
  boundary <- range(data$x)
  data <- add_spline(data, knots, boundary)
  outbreaks <- unique(data$replicate)
  fold_of <- setNames(sample(rep_len(seq_len(N_FOLDS), length(outbreaks))), outbreaks)
  data$fold <- fold_of[as.character(data$replicate)]

  # Range of start shares every trigger reaches.
  support <- data |>
    dplyr::group_by(trigger) |>
    dplyr::summarise(lo = stats::quantile(x, 0.05), hi = stats::quantile(x, 0.95), .groups = "drop")
  common <- c(max(support$lo), min(support$hi))
  in_common <- data$x >= common[1] & data$x <= common[2]
  data_common <- data[in_common, ]

  # 1. All rows: A and B.
  pred_all <- purrr::map(formulas[c("A_start_share_only", "B_plus_trigger")], oof_predict, data = data)
  scores_all <- purrr::imap_dfr(pred_all, function(p, m) score(p, data$contained, m, "all rows"))

  # 2. Common range: A, B, C.
  pred_common <- purrr::map(formulas, oof_predict, data = data_common)
  scores_common <- purrr::imap_dfr(pred_common, function(p, m) score(p, data_common$contained, m, "common range"))

  # 3. Transition zone: rows of the common range where A predicts 5-95%.
  zone <- pred_common$A_start_share_only >= 0.05 & pred_common$A_start_share_only <= 0.95
  scores_zone <- if (sum(zone) > 0) {
    purrr::imap_dfr(pred_common, function(p, m) score(p[zone], data_common$contained[zone], m, "transition zone"))
  } else {
    tibble::tibble()
  }

  # Sideways shift: B and C fitted on the common range, curves evaluated
  # on a grid across it, one curve per trigger.
  grid <- tidyr::expand_grid(x = seq(common[1], common[2], length.out = GRID_POINTS),
                             trigger = factor(levels(data$trigger), levels = levels(data$trigger))) |>
    add_spline(knots, boundary)
  crossings <- purrr::map_dfr(c("B_plus_trigger", "C_times_trigger"), function(m) {
    fit <- fit_glm(formulas[[m]], data_common)
    grid$p <- stats::predict(fit, newdata = grid, type = "response")
    purrr::map_dfr(split(grid, grid$trigger), function(g) {
      g <- g[order(g$x), ]
      purrr::map_dfr(LEVELS, function(l) {
        cs <- crossing_share(g$x, g$p, l)
        tibble::tibble(model = m, trigger = as.character(g$trigger[1]), level = l,
                       share = cs$share, status = cs$status)
      })
    })
  })

  list(
    scores = dplyr::bind_rows(scores_all, scores_common, scores_zone),
    crossings = crossings,
    common = tibble::tibble(common_share_low = 10^common[1], common_share_high = 10^common[2],
                            n_rows = nrow(data), n_common = nrow(data_common), n_zone = sum(zone),
                            n_outbreaks = length(outbreaks))
  )
}

# --- Fits: one per R0 x restriction length -----------------------------------
results <- rows |>
  dplyr::group_by(r0, t2) |>
  dplyr::group_split() |>
  purrr::map(function(d) {
    message(sprintf("R0 = %s, t2 = %s: %d rows", d$r0[1], d$t2[1], nrow(d)))
    list(r0 = d$r0[1], t2 = d$t2[1], out = analyse(d))
  })

tag <- function(part) {
  purrr::map_dfr(results, function(r) r$out[[part]] |> dplyr::mutate(r0 = r$r0, t2 = r$t2)) |>
    dplyr::select(r0, t2, dplyr::everything())
}

ranges <- tag("common")
cv_scores <- tag("scores")

# Change in Brier score from adding the trigger, relative to start share
# alone (positive = the trigger improves prediction).
cv_gain <- cv_scores |>
  dplyr::select(r0, t2, subset, model, brier, auc) |>
  tidyr::pivot_wider(names_from = model, values_from = c(brier, auc)) |>
  dplyr::mutate(
    brier_gain_B_pct = 100 * (brier_A_start_share_only - brier_B_plus_trigger) / brier_A_start_share_only,
    brier_gain_C_pct = 100 * (brier_A_start_share_only - brier_C_times_trigger) / brier_A_start_share_only,
    auc_gain_B = auc_B_plus_trigger - auc_A_start_share_only,
    auc_gain_C = auc_C_times_trigger - auc_A_start_share_only
  ) |>
  dplyr::select(r0, t2, subset, brier_A_start_share_only, brier_gain_B_pct, brier_gain_C_pct,
                auc_A_start_share_only, auc_gain_B, auc_gain_C)

crossings <- tag("crossings")

# Largest ratio between triggers of the share at which containment falls
# to each level, over triggers whose curve crosses that level inside the
# common range. NA = fewer than two triggers cross it there.
shift_table <- crossings |>
  dplyr::group_by(r0, t2, model, level) |>
  dplyr::summarise(
    n_triggers_crossing = sum(status == "crossed"),
    lowest_share = if (n_triggers_crossing >= 2) min(share[status == "crossed"]) else NA_real_,
    highest_share = if (n_triggers_crossing >= 2) max(share[status == "crossed"]) else NA_real_,
    max_ratio = highest_share / lowest_share,
    .groups = "drop"
  )

crossing_table <- crossings |>
  dplyr::arrange(r0, t2, model, dplyr::desc(level), trigger)

ranges
cv_scores
cv_gain
shift_table
crossing_table

# --- Save ---------------------------------------------------------------------
if (TOY_CHECK) stop("Toy check finished; set TOY_CHECK <- FALSE and run again for the real analysis.")
output_tables <- list(common_range = ranges, cv_scores = cv_scores, cv_gain_from_trigger = cv_gain,
                      sideways_shift = shift_table, crossing_shares = crossing_table)
writeLines(
  unlist(purrr::imap(output_tables, function(tbl, name) {
    c(paste0("### ", name), capture.output(print(as.data.frame(tbl), digits = 4, max = 1e6)), "")
  })),
  "results/collapse_test_output.txt"
)
