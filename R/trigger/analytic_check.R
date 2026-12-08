# ============================================================================
# Analytical check of the containment boundary (2026-10-13)
#
# Question: can a branching-process approximation, built only from model
# parameters, predict the share infected at the restriction start at which
# containment (final attack rate < 10%) falls to 90% and to 50%? The
# simulated values are those of Fig 3 / Table S4. Nothing here is fitted
# to containment outcomes.
#
# Approximation (matches the simulator's timing, src/hubsim/fastsim.py):
#   - A person infected on day d transmits on days d+1, ..., d+7. Given that
#     an edge transmits, the day it does so is k = 1..7 with weight
#     w_k ~ (1 - beta)^(k-1) beta. Expected offspring on day k is R w_k,
#     with R = R0 before and after the restriction and R = R_r (restricted
#     effective reproduction number, from the run) during it.
#   - Early growth: daily growth factor lambda from 1 = sum_k R0 w_k
#     lambda^(-k). Then a share c_a = lambda^(-a) (1 - 1/lambda) of everyone
#     infected so far has already spent a days infectious (a = 0..6), and
#     the infectious share is alpha = 1 - lambda^(-7) of the cumulative
#     share z_s. This is why z_s alone locates the outbreak, whatever the
#     trigger.
#   - Size bound: expected infections during an L-day restriction, per
#     unit z_s, from the same age structure (mean of the branching
#     process). Final share about z_s M_L; contained only if z_s M_L < 10%.
#   - Extinction bound: offspring Poisson, so for one person aged a at the
#     start the probability that their chain never takes off is e_a(0),
#     from the backward recursion
#         e_a(s) = exp(-R(s) w_(a+1) (1 - e_0(s+1))) e_(a+1)(s+1),  e_7 = 1,
#     with e(L) the extinction probabilities of the unrestricted process
#     after release (R_post = R0 (1 - z_s M_L), homogeneous depletion).
#     All N z_s c_a chains must fail:
#         P_ext(z_s) = exp(N z_s sum_a c_a log e_a(0)).
#   - Predicted containment: P(z_s) = P_ext(z_s) if z_s M_L < 10%, else 0.
#
# Two versions of lambda, both independent of containment outcomes:
#   theory     from the Euler-Lotka equation above
#   observed   from the unrestricted runs: days from 1% to 5% of the
#              population infected (population-trigger days), large
#              outbreaks only
#
# Simulated reference: share at which containment falls to 90% and 50%,
# from a logistic regression on a natural spline (4 df) of log10(start
# share), all triggers pooled (model A of collapse_test.R).
#
# Known simplifications (stated so the comparison is read correctly):
# Poisson offspring instead of network degree; no local depletion around
# infected people; homogeneous depletion after release; the infectious
# pool at the start is taken as in pure exponential growth.
#
# Outputs:
#   results/analytic_check_output.txt   tables
#   figures/figureS_analytic_containment.png  simulated (points) vs
#                                           approximation (line), SI figure
# Run time: a minute or two (reads the main run once).
# Packages: dplyr, tidyr, purrr, tibble, arrow, splines, ggplot2.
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
library(ggplot2)

source("R/trigger/trigger_helpers.R")   # read_trigger_run()
source("R/R/theme.R")                   # theme_hubs()

DATA_DIR <- "data/processed/trigger_v2"
MAIN_STEM <- "trigger_exponential_thin_n10000"
N <- 10000
D <- 7                                  # infectious period (days)
CONTAINMENT_THRESHOLD <- 0.10
T2_VALUES <- c(30, 45, 60, 90)          # restriction lengths compared
LEVELS <- c(0.90, 0.50)
SPLINE_DF <- 4
SHARE_FLOOR <- 1e-4
Z_GRID <- 10^seq(-3, log10(0.5), length.out = 600)

# --- Data ---------------------------------------------------------------------
run <- read_trigger_run(MAIN_STEM, DATA_DIR)

large <- run$replicates |>
  dplyr::filter(large_outbreak) |>
  dplyr::select(r0, replicate, cf_attack_rate)

# Model inputs per R0 (structure only, no outcomes): beta and R_r.
inputs <- run$replicates |>
  dplyr::group_by(r0) |>
  dplyr::summarise(beta = mean(beta), r_restricted = mean(restricted_reff), .groups = "drop")

# Observed growth: days from 1% to 5% of the population infected.
observed_growth <- run$triggers |>
  dplyr::filter(trigger_type == "population", delay == 0, threshold %in% c(0.01, 0.05)) |>
  dplyr::mutate(trigger_day = as.numeric(trigger_day)) |>
  dplyr::inner_join(large, by = c("r0", "replicate")) |>
  dplyr::select(r0, replicate, threshold, trigger_day) |>
  tidyr::pivot_wider(names_from = threshold, values_from = trigger_day, names_prefix = "day_") |>
  dplyr::filter(!is.na(day_0.01), !is.na(day_0.05)) |>
  dplyr::group_by(r0) |>
  dplyr::summarise(mean_days_1_to_5 = mean(day_0.05 - day_0.01),
                   lambda_observed = exp(log(5) / mean_days_1_to_5), .groups = "drop")

# Same rows as collapse_test.R: one per large outbreak x trigger setting x
# restriction length, with the start share and whether it was contained.
rows <- run$triggers |>
  dplyr::mutate(t1 = as.numeric(t1)) |>
  dplyr::filter(!is.na(t1)) |>
  dplyr::inner_join(large, by = c("r0", "replicate")) |>
  dplyr::select(r0, replicate, t1, pop_frac_at_t1, cf_attack_rate) |>
  dplyr::cross_join(tibble::tibble(t2 = as.numeric(T2_VALUES))) |>
  dplyr::left_join(
    run$outcomes |>
      dplyr::mutate(t1 = as.numeric(t1), t2 = as.numeric(t2)) |>
      dplyr::filter(t2 %in% T2_VALUES) |>
      dplyr::select(r0, replicate, t1, t2, attack_rate),
    by = c("r0", "replicate", "t1", "t2")
  ) |>
  dplyr::mutate(
    attack = dplyr::coalesce(attack_rate, cf_attack_rate),
    contained = as.integer(attack < CONTAINMENT_THRESHOLD),
    start_share = dplyr::coalesce(pop_frac_at_t1, 0),
    x = log10(pmax(start_share, SHARE_FLOOR))
  ) |>
  dplyr::select(r0, t2, start_share, x, contained)
rm(run)

# --- Approximation ------------------------------------------------------------
# Day-of-transmission weights w_1..w_D.
transmission_weights <- function(beta) {
  w <- (1 - beta)^(0:(D - 1)) * beta
  w / sum(w)
}

# Daily growth factor: root of sum_k R0 w_k lambda^-k = 1 (left side is
# R0 at lambda = 1 and below 1 at lambda = R0 + 1).
growth_factor <- function(r0, w) {
  stats::uniroot(function(l) sum(r0 * w * l^(-seq_along(w))) - 1,
                 lower = 1 + 1e-9, upper = r0 + 1, tol = 1e-12)$root
}

# Share of the cumulative infected with age a = 0..D-1 (days already
# infectious) in pure exponential growth.
age_shares <- function(lambda) lambda^(-(0:(D - 1))) * (1 - 1 / lambda)

# M_L: expected (cumulative at start + infections during the restriction)
# per unit cumulative share at the start.
size_multiplier <- function(c_a, w, r_restricted, L) {
  n <- c_a
  total_new <- 0
  for (s in seq_len(L)) {
    new <- sum(n * r_restricted * w)          # person aged a transmits with weight w_(a+1)
    total_new <- total_new + new
    n <- c(new, n[-D])                        # age by one day; age D-1 recovers
  }
  1 + total_new
}

# Ultimate extinction probabilities e_0..e_(D-1) for the unrestricted
# process with reproduction number r (Poisson offspring).
stationary_extinction <- function(r, w) {
  # e0 = smallest root of e = exp(-r (1 - e)); 1 when r <= 1.
  e0 <- if (r <= 1.001) 1 else
    stats::uniroot(function(e) e - exp(-r * (1 - e)), lower = 0, upper = 1 - 1e-9, tol = 1e-12)$root
  tail_w <- rev(cumsum(rev(w)))               # sum of w_k for k > a, a = 0..D-1
  exp(-r * (1 - e0) * tail_w)
}

# e_a(0): probability that the chain of a person aged a at the restriction
# start never takes off, for an L-day restriction then R_post.
chain_extinction <- function(w, r_restricted, r_post, L) {
  e <- stationary_extinction(r_post, w)
  for (s in rev(seq_len(L))) {
    e <- exp(-r_restricted * w * (1 - e[1])) * c(e[-1], 1)
  }
  e
}

predict_curve <- function(r0, beta, r_restricted, lambda, L) {
  w <- transmission_weights(beta)
  c_a <- age_shares(lambda)
  m <- size_multiplier(c_a, w, r_restricted, L)
  p_ext <- vapply(Z_GRID, function(z) {
    r_post <- r0 * max(0, 1 - z * m)
    e <- chain_extinction(w, r_restricted, r_post, L)
    exp(N * z * sum(c_a * log(e)))
  }, numeric(1))
  tibble::tibble(start_share = Z_GRID, p_extinct = p_ext,
                 size_ok = Z_GRID * m < CONTAINMENT_THRESHOLD,
                 p_contained = ifelse(size_ok, p_extinct, 0),
                 m_L = m, alpha = sum(c_a))
}

# First share (moving up) at which a decreasing curve falls below `level`,
# interpolated in log share.
crossing_share <- function(x, p, level) {
  i <- which(p < level)
  if (length(i) == 0) return(NA_real_)
  i <- i[1]
  if (i == 1) return(-Inf)                    # already below at the lower edge
  10^(x[i - 1] + (level - p[i - 1]) * (x[i] - x[i - 1]) / (p[i] - p[i - 1]))
}

# Share at which the extinction bound alone falls to `level`, and the
# size bound alone (z_c / M_L).
bound_crossings <- function(curve, level) {
  tibble::tibble(level = level,
                 extinction_bound = crossing_share(log10(curve$start_share), curve$p_extinct, level),
                 size_bound = CONTAINMENT_THRESHOLD / curve$m_L[1],
                 predicted = crossing_share(log10(curve$start_share), curve$p_contained, level))
}

lambdas <- inputs |>
  dplyr::left_join(observed_growth, by = "r0") |>
  dplyr::mutate(lambda_theory = purrr::map2_dbl(r0, beta, function(r, b) growth_factor(r, transmission_weights(b))),
                alpha_theory = 1 - lambda_theory^(-D),
                alpha_observed = 1 - lambda_observed^(-D))

curves <- tidyr::expand_grid(lambdas, t2 = T2_VALUES, lambda_version = c("theory", "observed")) |>
  dplyr::mutate(curve = purrr::pmap(
    list(r0, beta, r_restricted, ifelse(lambda_version == "theory", lambda_theory, lambda_observed), t2),
    function(r0, beta, rr, lambda, L) predict_curve(r0, beta, rr, lambda, L)
  ))

predicted <- curves |>
  dplyr::mutate(b = purrr::map(curve, function(cv) purrr::map_dfr(LEVELS, bound_crossings, curve = cv)),
                m_L = purrr::map_dbl(curve, function(cv) cv$m_L[1])) |>
  dplyr::select(r0, t2, lambda_version, m_L, b) |>
  tidyr::unnest(b)

# --- Simulated crossings (model A of collapse_test.R, all rows) --------------
simulated <- rows |>
  dplyr::group_by(r0, t2) |>
  dplyr::group_modify(function(d, key) {
    knots <- stats::quantile(d$x, probs = seq(0, 1, length.out = SPLINE_DF + 1)[-c(1, SPLINE_DF + 1)],
                             names = FALSE)
    boundary <- range(d$x)
    basis <- splines::ns(d$x, knots = knots, Boundary.knots = boundary)
    fit <- suppressWarnings(stats::glm(d$contained ~ basis, family = stats::binomial()))
    grid_x <- seq(stats::quantile(d$x, 0.01), stats::quantile(d$x, 0.99), length.out = 400)
    grid_basis <- splines::ns(grid_x, knots = knots, Boundary.knots = boundary)
    p <- as.vector(stats::plogis(cbind(1, grid_basis) %*% stats::coef(fit)))
    tibble::tibble(level = LEVELS,
                   simulated = purrr::map_dbl(LEVELS, function(l) crossing_share(grid_x, p, l)))
  }) |>
  dplyr::ungroup()

comparison <- predicted |>
  dplyr::left_join(simulated, by = c("r0", "t2", "level")) |>
  dplyr::mutate(binding = dplyr::case_when(
                  is.na(predicted) ~ "neither",
                  extinction_bound < size_bound ~ "extinction",
                  TRUE ~ "size"),
                ratio_predicted_to_simulated = predicted / simulated) |>
  dplyr::arrange(lambda_version, r0, t2, dplyr::desc(level)) |>
  dplyr::select(lambda_version, r0, t2, level, simulated, predicted, ratio_predicted_to_simulated,
                extinction_bound, size_bound, binding, m_L)
# Shares: -Inf = below the level already at the lowest share considered;
# NA = never falls below it.

lambdas
comparison

# --- Draft figure: simulated containment (points) vs approximation (lines) ---
breaks <- 10^seq(-3, log10(0.6), by = 0.1)
binned <- rows |>
  dplyr::filter(start_share > 0) |>
  dplyr::mutate(bin = cut(start_share, breaks, include.lowest = TRUE)) |>
  dplyr::filter(!is.na(bin)) |>
  dplyr::group_by(r0, t2, bin) |>
  dplyr::summarise(start_share = 10^mean(x), contained = mean(contained), n = dplyr::n(), .groups = "drop") |>
  dplyr::filter(n >= 50)

# SI figure: simulated containment (points) and the approximation with
# growth from theory (line). The observed-growth version differs by at
# most a few percent in start share and is reported in the table only.
curve_lines <- curves |>
  dplyr::filter(lambda_version == "theory") |>
  dplyr::select(r0, t2, curve) |>
  tidyr::unnest(curve)

facet_labels <- ggplot2::labeller(
  r0 = function(v) paste0("R0 = ", v),
  t2 = function(v) paste0(v, " days")
)

figure_s <- ggplot() +
  geom_point(data = binned, aes(start_share, contained), color = "black", size = 1.2) +
  geom_line(data = curve_lines, aes(start_share, p_contained), color = "#D55E00", linewidth = 0.8) +
  facet_grid(r0 ~ t2, labeller = facet_labels) +
  scale_x_log10(labels = function(v) paste0(signif(100 * v, 2), "%")) +
  scale_y_continuous(labels = function(v) paste0(100 * v, "%")) +
  coord_cartesian(xlim = c(1e-3, 0.5)) +
  labs(x = "Percentage infected when the restriction starts", y = "Outbreaks contained") +
  theme_hubs()
figure_s

ggsave("figures/figureS_analytic_containment.png", figure_s, width = 10, height = 6.5, dpi = 300)

# --- Save tables --------------------------------------------------------------
output_tables <- list(inputs_and_growth = lambdas, crossing_comparison = comparison)
writeLines(
  unlist(purrr::imap(output_tables, function(tbl, name) {
    c(paste0("### ", name), capture.output(print(as.data.frame(tbl), digits = 4)), "")
  })),
  "results/analytic_check_output.txt"
)
