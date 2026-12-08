# ============================================================================
# Analytical approximations, part 2 (2026-10-13)
#
# Builds on R/trigger/analytic_check.R (containment vs start share). Two
# questions, answered from model parameters only (nothing is fitted to
# simulated alarms or containment):
#
# 1. From sentinel group to start share, and on to containment.
#    Edge-based approximation for configuration-model networks (Miller and
#    Volz): a person with k contacts is still susceptible with probability
#    theta^k, with theta shared by the whole population. So for any group G
#        share of G infected          = 1 - sum_k g_k theta^k
#        share of population infected = 1 - sum_k p_k theta^k
#    and time drops out. Sentinel group degrees g_k: top of p_k (most
#    connected), k p_k / <k> (random acquaintance), p_k (random). The alarm
#    is the day the ceil(threshold x size)-th member is infected; members
#    are taken as infected independently with the group's mean probability,
#    so the alarm has a distribution over the population share z.
#    Simulated pop_frac_at_trigger counts everyone infected by the END of
#    the alarm day, and the alarm case arrives on average mid-day, so the
#    predicted share is multiplied by lambda^(1/2). The start share is
#    that times lambda^delay (pop_frac_at_t1 counts infections up to day
#    trigger_day + delay). Containment for each setting = mean of the
#    containment curve (analytic_check.R) over the alarm distribution.
#    Networks: exponential (main), Poisson (matched R_eff and same
#    restriction), power law.
#
# 2. Population size. The extinction bound depends on the NUMBER of people
#    infectious at the start (N z_s), not only the share, so at the same
#    share larger populations should need a smaller start share when the
#    restriction is short. The size bound (z_c / M_L) does not depend on N.
#    Compared on the N = 2,500 / 5,000 / 10,000 / 20,000 runs.
#
# Simplifications: Poisson offspring; degree distributions before
# multi-edges are removed (the power law loses the most); group members
# infected independently given theta; exponential growth for the
# lambda^(1/2 + delay) step (less accurate for alarms late in the outbreak).
#
# Outputs (SI figures S12-S14 and the numbers in the SI section):
#   results/analytic_sentinel_size_output.txt
#   figures/figureS_analytic_alarm.png   predicted vs simulated median share
#                                       infected at the alarm
#   figures/figureS_analytic_chain.png   predicted vs simulated containment,
#                                       one point per sentinel setting
#   figures/figureS_analytic_size.png    containment vs start share by N:
#                                       simulated (points), predicted (lines)
# Run time: several minutes (reads seven runs, one at a time).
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

source("R/trigger/trigger_helpers.R")     # read_trigger_run()
source("R/trigger/analytic_functions.R")
source("R/R/theme.R")                     # theme_hubs()

DATA_DIR <- "data/processed/trigger_v2"
D <- 7
CUTOFF <- 0.10
T2_VALUES <- c(30, 45, 60, 90)
T2_FIGURE <- c(30, 60)
LEVELS <- c(0.90, 0.50)
SPLINE_DF <- 4
SHARE_FLOOR <- 1e-4
Z_GRID <- 10^seq(-4, log10(0.6), length.out = 400)

networks <- tibble::tribble(
  ~network,                    ~stem,                                       ~distribution, ~mean_degree, ~n_nodes,
  "Exponential (main)",        "trigger_exponential_thin_n10000",           "exponential", 10,           10000,
  "Poisson, matched R_eff",    "trigger_poisson_thin_n10000_kb11.5_kr2.9",  "poisson",     11.5,         10000,
  "Poisson, same restriction", "trigger_poisson_thin_n10000_kb11.5",        "poisson",     11.5,         10000,
  "Power law",                 "trigger_powerlaw_thin_n10000_kb11.5",       "powerlaw",    11.5,         10000
)
# mean_degree = the generator's argument (the exponential one is nominal 10,
# realized 11.5; see src/hubsim/networks.py).

sizes <- tibble::tribble(
  ~n_nodes, ~stem,
  2500,     "trigger_exponential_thin_n2500",
  5000,     "trigger_exponential_thin_n5000",
  10000,    "trigger_exponential_thin_n10000",
  20000,    "trigger_exponential_thin_n20000"
)

STRATEGIES <- c("most_connected", "random_acquaintance", "random")
GROUP_FRACTIONS <- c(0.005, 0.01, 0.02, 0.05, 0.10)
THRESHOLDS <- c(0.01, 0.02, 0.05, 0.10, 0.20)
DELAYS <- c(0, 3, 7, 15)

# --- Data helpers ---------------------------------------------------------------
# Model inputs per R0 (structure only): beta, R_r, theoretical growth.
run_inputs <- function(run) {
  run$replicates |>
    dplyr::group_by(r0) |>
    dplyr::summarise(beta = mean(beta), r_restricted = mean(restricted_reff), .groups = "drop") |>
    dplyr::mutate(lambda = purrr::map2_dbl(r0, beta, function(r, b) growth_factor(r, transmission_weights(b, D))))
}

# One row per large outbreak x trigger setting x restriction length, for
# restrictions that started.
build_rows <- function(run) {
  large <- run$replicates |>
    dplyr::filter(large_outbreak) |>
    dplyr::select(r0, replicate, cf_attack_rate)
  run$triggers |>
    dplyr::mutate(t1 = as.numeric(t1)) |>
    dplyr::filter(!is.na(t1)) |>
    dplyr::inner_join(large, by = c("r0", "replicate")) |>
    dplyr::select(r0, replicate, trigger_type, strategy, group_fraction, threshold, delay, t1,
                  pop_frac_at_t1, cf_attack_rate) |>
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
      contained = as.integer(attack < CUTOFF),
      start_share = dplyr::coalesce(pop_frac_at_t1, 0),
      x = log10(pmax(start_share, SHARE_FLOOR))
    ) |>
    dplyr::select(r0, t2, trigger_type, strategy, group_fraction, threshold, delay, start_share, x, contained)
}

# Simulated share at which containment falls to each level: logistic
# regression on a natural spline (4 df) of log10(start share), all
# triggers pooled (model A of collapse_test.R).
simulated_crossings <- function(rows) {
  rows |>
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
      tibble::tibble(level = LEVELS, simulated = purrr::map_dbl(LEVELS, function(l) crossing_share(grid_x, p, l)))
    }) |>
    dplyr::ungroup()
}

# Predicted containment curves for one run: one per R0 x restriction length.
predicted_curves <- function(inputs, n_nodes) {
  tidyr::expand_grid(inputs, t2 = T2_VALUES) |>
    dplyr::mutate(curve = purrr::pmap(list(r0, beta, r_restricted, lambda, t2), function(r0, beta, rr, lambda, L) {
      containment_curve(Z_GRID, n_nodes, D, r0, beta, rr, lambda, L, CUTOFF)
    }))
}

# Containment curve evaluated at any share (interpolated in log share;
# below the grid = value at its lowest share, above = 0).
evaluate_curve <- function(curve, z) {
  stats::approx(log10(curve$start_share), curve$p_contained, xout = log10(pmax(z, 1e-12)),
                yleft = curve$p_contained[1], yright = 0)$y
}

binned_containment <- function(rows) {
  breaks <- 10^seq(-3, log10(0.6), by = 0.1)
  rows |>
    dplyr::filter(start_share > 0) |>
    dplyr::mutate(bin = cut(start_share, breaks, include.lowest = TRUE)) |>
    dplyr::filter(!is.na(bin)) |>
    dplyr::group_by(r0, t2, bin) |>
    dplyr::summarise(start_share = 10^mean(x), contained = mean(contained), n = dplyr::n(), .groups = "drop") |>
    dplyr::filter(n >= 50)
}

# ============================================================================
# Part 1. Sentinel group -> share infected at the alarm -> containment
# ============================================================================
alarm_results <- list()
chain_results <- list()

for (i in seq_len(nrow(networks))) {
  net <- networks[i, ]
  message("Part 1: ", net$network)
  run <- read_trigger_run(net$stem, DATA_DIR)
  inputs <- run_inputs(run)
  large_ids <- run$replicates |> dplyr::filter(large_outbreak) |> dplyr::select(r0, replicate)

  # Predicted alarm distribution for every sentinel setting (does not
  # depend on R0: the theta mapping uses only the degree distribution).
  pmf <- degree_pmf(net$distribution, net$mean_degree, net$n_nodes)
  grid <- theta_grid(pmf)
  settings <- tidyr::expand_grid(strategy = STRATEGIES, group_fraction = GROUP_FRACTIONS, threshold = THRESHOLDS) |>
    dplyr::mutate(size = as.integer(round(group_fraction * net$n_nodes)),
                  cases = pmax(1L, as.integer(ceiling(threshold * size - 1e-9))))
  settings$cdf <- purrr::pmap(list(settings$strategy, settings$group_fraction, settings$size, settings$cases),
                              function(s, f, size, cases) alarm_cdf(grid, group_pmf(pmf, s, f), size, cases))

  # Simulated share infected by the end of the alarm day (delay 0 rows).
  sim_alarm <- run$triggers |>
    dplyr::filter(trigger_type == "sentinel", delay == 0, !is.na(pop_frac_at_trigger)) |>
    dplyr::inner_join(large_ids, by = c("r0", "replicate")) |>
    dplyr::group_by(r0, strategy, group_fraction, threshold) |>
    dplyr::summarise(sim_median = stats::median(pop_frac_at_trigger), n_sim = dplyr::n(), .groups = "drop")

  alarm_results[[net$network]] <- tidyr::expand_grid(settings, inputs) |>
    dplyr::mutate(pred_median_crossing = purrr::map_dbl(cdf, function(cdf) {
                    if (max(cdf) <= 0) return(NA_real_)
                    cdf_quantile(grid$z, cdf / max(cdf), 0.5)   # median among outbreaks that raise the alarm
                  }),
                  pred_median = pred_median_crossing * sqrt(lambda)) |>
    dplyr::select(r0, strategy, group_fraction, threshold, pred_median_crossing, pred_median) |>
    dplyr::inner_join(sim_alarm, by = c("r0", "strategy", "group_fraction", "threshold")) |>
    dplyr::mutate(network = net$network, ratio = pred_median / sim_median)

  # Containment for every setting: predicted (mean of the containment
  # curve over the alarm distribution) vs simulated.
  curves <- predicted_curves(inputs, net$n_nodes)
  rows <- build_rows(run)
  rm(run); gc()
  sim_chain <- rows |>
    dplyr::filter(trigger_type == "sentinel") |>
    dplyr::group_by(r0, t2, strategy, group_fraction, threshold, delay) |>
    dplyr::summarise(sim_contained = mean(contained), n_sim = dplyr::n(), .groups = "drop")
  rm(rows); gc()

  pred_chain <- tidyr::expand_grid(settings, delay = DELAYS, curves |> dplyr::select(r0, t2, lambda, curve)) |>
    dplyr::mutate(pred_contained = purrr::pmap_dbl(list(cdf, curve, lambda, delay), function(cdf, curve, lambda, delay) {
      weight <- diff(c(0, cdf))
      if (sum(weight) <= 0) return(NA_real_)
      start <- grid$z * lambda^(0.5 + delay)
      sum(weight * evaluate_curve(curve, start)) / sum(weight)
    })) |>
    dplyr::select(r0, t2, strategy, group_fraction, threshold, delay, pred_contained)

  chain_results[[net$network]] <- pred_chain |>
    dplyr::inner_join(sim_chain, by = c("r0", "t2", "strategy", "group_fraction", "threshold", "delay")) |>
    dplyr::mutate(network = net$network)
}

alarm_table <- dplyr::bind_rows(alarm_results)
chain_table <- dplyr::bind_rows(chain_results)

# Summaries.
alarm_summary <- alarm_table |>
  dplyr::group_by(network, strategy) |>
  dplyr::summarise(n_settings = dplyr::n(),
                   median_ratio = stats::median(ratio),
                   ratio_q10 = stats::quantile(ratio, 0.10),
                   ratio_q90 = stats::quantile(ratio, 0.90),
                   cor_log = stats::cor(log(pred_median), log(sim_median)),
                   .groups = "drop")

chain_summary <- chain_table |>
  dplyr::group_by(network, t2) |>
  dplyr::summarise(n_settings = dplyr::n(),
                   mean_abs_error = mean(abs(pred_contained - sim_contained)),
                   max_abs_error = max(abs(pred_contained - sim_contained)),
                   share_within_10pts = mean(abs(pred_contained - sim_contained) <= 0.10),
                   mean_error = mean(pred_contained - sim_contained),
                   correlation = stats::cor(pred_contained, sim_contained),
                   .groups = "drop")

# The reference setting of the paper (1% group, 5% threshold).
chain_reference <- chain_table |>
  dplyr::filter(group_fraction == 0.01, threshold == 0.05, delay %in% c(0, 3), t2 %in% c(30, 60)) |>
  dplyr::arrange(network, t2, delay, r0, strategy) |>
  dplyr::select(network, r0, t2, delay, strategy, sim_contained, pred_contained)

alarm_summary
chain_summary
chain_reference

# ============================================================================
# Part 2. Population size
# ============================================================================
size_crossings <- list()
size_binned <- list()
size_lines <- list()

for (i in seq_len(nrow(sizes))) {
  sz <- sizes[i, ]
  message("Part 2: N = ", sz$n_nodes)
  run <- read_trigger_run(sz$stem, DATA_DIR)
  inputs <- run_inputs(run)
  rows <- build_rows(run)
  rm(run); gc()

  curves <- predicted_curves(inputs, sz$n_nodes)
  predicted <- curves |>
    dplyr::mutate(p = purrr::map(curve, function(cv) tibble::tibble(
      level = LEVELS,
      predicted = purrr::map_dbl(LEVELS, function(l) crossing_share(log10(cv$start_share), cv$p_contained, l)),
      size_bound = CUTOFF / cv$m_L[1]))) |>
    dplyr::select(r0, t2, p) |>
    tidyr::unnest(p)

  size_crossings[[i]] <- simulated_crossings(rows) |>
    dplyr::left_join(predicted, by = c("r0", "t2", "level")) |>
    dplyr::mutate(n_nodes = sz$n_nodes)
  size_binned[[i]] <- binned_containment(rows) |> dplyr::mutate(n_nodes = sz$n_nodes)
  size_lines[[i]] <- curves |>
    dplyr::select(r0, t2, curve) |>
    tidyr::unnest(curve) |>
    dplyr::mutate(n_nodes = sz$n_nodes)
  rm(rows); gc()
}

size_table <- dplyr::bind_rows(size_crossings) |>
  dplyr::arrange(r0, t2, dplyr::desc(level), n_nodes) |>
  dplyr::select(r0, t2, level, n_nodes, simulated, predicted, size_bound)
# Shares: -Inf = below the level at the lowest share considered; NA = never.

# Ratio of the crossing share at N = 2,500 to that at N = 20,000:
# about 1 = share alone is enough; about 8 = the number infectious matters.
size_ratio <- size_table |>
  dplyr::filter(n_nodes %in% c(2500, 20000)) |>
  tidyr::pivot_wider(id_cols = c(r0, t2, level), names_from = n_nodes, values_from = c(simulated, predicted)) |>
  dplyr::mutate(simulated_ratio_2500_to_20000 = simulated_2500 / simulated_20000,
                predicted_ratio_2500_to_20000 = predicted_2500 / predicted_20000)

size_table
size_ratio

# ============================================================================
# SI figures (no titles; descriptions are in the LaTeX captions)
# ============================================================================
strategy_labels <- c(most_connected = "Most connected", random_acquaintance = "Random acquaintance",
                     random = "Random")
strategy_colors <- c("Most connected" = "#D55E00", "Random acquaintance" = "#0072B2", "Random" = "#009E73")
facet_labels <- ggplot2::labeller(r0 = function(v) paste0("R0 = ", v), t2 = function(v) paste0(v, " days"))
percent <- function(v) paste0(signif(100 * v, 2), "%")

alarm_plot <- ggplot(alarm_table, aes(sim_median, pred_median,
                                      color = factor(strategy_labels[strategy], levels = strategy_labels),
                                      shape = network)) +
  geom_abline(slope = 1, intercept = 0, color = "grey50", linetype = "dashed") +
  geom_point(size = 1.6, alpha = 0.8) +
  facet_wrap(~ r0, labeller = ggplot2::labeller(r0 = function(v) paste0("R0 = ", v))) +
  scale_x_log10(labels = percent) +
  scale_y_log10(labels = percent) +
  scale_color_manual(values = strategy_colors, name = NULL) +
  scale_shape_manual(values = c(16, 17, 15, 3), name = NULL) +
  labs(x = "Percentage infected at the alarm, simulated (median)", y = "Percentage infected at the alarm, predicted") +
  theme_hubs() +
  theme(legend.box = "vertical")
alarm_plot
ggsave("figures/figureS_analytic_alarm.png", alarm_plot, width = 10, height = 4.8, dpi = 300)

chain_plot <- ggplot(dplyr::filter(chain_table, t2 %in% T2_FIGURE),
                     aes(sim_contained, pred_contained, color = factor(strategy_labels[strategy], levels = strategy_labels))) +
  geom_abline(slope = 1, intercept = 0, color = "grey50", linetype = "dashed") +
  geom_point(size = 0.9, alpha = 0.6) +
  facet_grid(t2 ~ network, labeller = ggplot2::labeller(t2 = function(v) paste0(v, " days"))) +
  scale_x_continuous(labels = function(v) paste0(100 * v, "%")) +
  scale_y_continuous(labels = function(v) paste0(100 * v, "%")) +
  scale_color_manual(values = strategy_colors, name = NULL) +
  coord_equal() +
  labs(x = "Outbreaks contained, simulated", y = "Outbreaks contained, predicted") +
  theme_hubs()
chain_plot
ggsave("figures/figureS_analytic_chain.png", chain_plot, width = 11, height = 6.2, dpi = 300)

size_colors <- c("2500" = "#E69F00", "5000" = "#009E73", "10000" = "#0072B2", "20000" = "#CC79A7")
size_plot <- ggplot() +
  geom_point(data = dplyr::filter(dplyr::bind_rows(size_binned), t2 %in% T2_FIGURE),
             aes(start_share, contained, color = factor(n_nodes)), size = 1.1) +
  geom_line(data = dplyr::filter(dplyr::bind_rows(size_lines), t2 %in% T2_FIGURE),
            aes(start_share, p_contained, color = factor(n_nodes)), linewidth = 0.7) +
  facet_grid(r0 ~ t2, labeller = facet_labels) +
  scale_x_log10(labels = percent) +
  scale_y_continuous(labels = function(v) paste0(100 * v, "%")) +
  scale_color_manual(values = size_colors, name = "N",
                     labels = c("2,500", "5,000", "10,000", "20,000")) +
  coord_cartesian(xlim = c(1e-3, 0.5)) +
  labs(x = "Percentage infected when the restriction starts", y = "Outbreaks contained") +
  theme_hubs()
size_plot
ggsave("figures/figureS_analytic_size.png", size_plot, width = 9, height = 7, dpi = 300)

# --- Save tables --------------------------------------------------------------
output_tables <- list(alarm_summary = alarm_summary, alarm_by_setting = alarm_table,
                      chain_summary = chain_summary, chain_reference_setting = chain_reference,
                      size_crossings = size_table, size_ratio = size_ratio)
writeLines(
  unlist(purrr::imap(output_tables, function(tbl, name) {
    c(paste0("### ", name), capture.output(print(as.data.frame(tbl), digits = 4, max = 1e6)), "")
  })),
  "results/analytic_sentinel_size_output.txt"
)
