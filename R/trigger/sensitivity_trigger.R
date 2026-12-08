# ============================================================================
# Sentinel-triggered restrictions: sensitivity analyses (2026-10-12)
#
# Run AFTER analysis_trigger.R (uses the same helpers, not its objects).
#
#   1. Fixed-day restrictions (Fig 1) on other networks and sizes:
#      containment and second waves for the main model, N = 2,500 / 5,000 /
#      20,000, the matched Poisson network, and a weaker restriction
#      (mean degree 6).
#   2. Sentinel-triggered containment under the weaker restriction
#      (mean degree 6 vs 4), reference setting.
#   3. Containment cutoff: Fig 4 (containment vs share infected at the
#      start) with "contained" defined as final attack < 5%, 10%, 20%.
#
# Data: data/processed/trigger_v2/ (the weaker-restriction run is
#   trigger_exponential_thin_n10000_kr6; sections that need it are skipped
#   if it is missing).
#
# Produces:
#   figures/figureS_trigger_calendar_size.png
#   figures/figureS_trigger_calendar_network.png
#   figures/figureS_trigger_weaker_restriction.png
#   figures/figureS_trigger_cutoff.png
#   results/sensitivity_output.txt  (key tables, for checking the numbers in the text)
#
# Run top-to-bottom in RStudio. Each summarise_trigger_run() call takes a
# minute or two; there are about nine of them.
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
library(ggplot2)
library(patchwork)

source("R/R/stats.R")              # wilson_ci()
source("R/R/theme.R")              # theme_hubs()
source("R/trigger/trigger_helpers.R")

DATA_DIR <- "data/processed/trigger_v2"
TARGET_CONTAINMENT <- 0.90
REFERENCE_GROUP_FRACTION <- 0.01
REFERENCE_THRESHOLD <- 0.05
label_r0 <- function(x) paste("R0 =", x)
strategy_levels <- c("most_connected", "random_acquaintance", "random", "population")
strategy_labels <- c(most_connected = "Most connected", random_acquaintance = "Random acquaintance",
                     random = "Random", population = "Whole population (perfect)")
label_strategy <- function(x) factor(x, levels = strategy_levels, labels = strategy_labels[strategy_levels])

variants <- tibble::tribble(
  ~variant,                               ~stem,                                       ~n_nodes,
  "Main (exponential, N = 10,000, k = 4)", "trigger_exponential_thin_n10000",            10000,
  "N = 2,500",                            "trigger_exponential_thin_n2500",             2500,
  "N = 5,000",                            "trigger_exponential_thin_n5000",             5000,
  "N = 20,000",                           "trigger_exponential_thin_n20000",            20000,
  "Poisson, matched R_eff",               "trigger_poisson_thin_n10000_kb11.5_kr2.9",   10000,
  "Poisson, same restriction (k = 4)",    "trigger_poisson_thin_n10000_kb11.5",         10000,
  "Power law",                            "trigger_powerlaw_thin_n10000_kb11.5",        10000,
  "Rewire restriction",                   "trigger_exponential_rewire_n10000",          10000,
  "Weaker restriction (k = 6)",           "trigger_exponential_thin_n10000_kr6",        10000,
  "Weaker restriction (k = 8)",           "trigger_exponential_thin_n10000_kr8",        10000
)
size_variants <- c("N = 2,500", "N = 5,000", "Main (exponential, N = 10,000, k = 4)", "N = 20,000")
network_variants <- c("Main (exponential, N = 10,000, k = 4)", "Rewire restriction", "Poisson, matched R_eff",
                      "Poisson, same restriction (k = 4)", "Power law", "Weaker restriction (k = 6)",
                      "Weaker restriction (k = 8)")
variants$available <- file.exists(file.path(DATA_DIR, sprintf("%s_replicates.parquet", variants$stem)))
variants
variants <- dplyr::filter(variants, available)
variant_levels <- variants$variant

# ============================================================================
# Summaries (the slow part)
# ============================================================================
summaries <- purrr::map(seq_len(nrow(variants)), function(i) {
  message("Summarising ", variants$variant[i])
  summarise_trigger_run(read_trigger_run(variants$stem[i], DATA_DIR), n_nodes = variants$n_nodes[i])
})
names(summaries) <- variants$variant

policy_all <- purrr::imap(summaries, function(s, name) dplyr::mutate(s$policy, variant = name)) |>
  dplyr::bind_rows() |>
  dplyr::mutate(variant = factor(variant, levels = variant_levels))
n_outbreaks_all <- purrr::imap(summaries, function(s, name) dplyr::mutate(s$n_outbreaks, variant = name)) |>
  dplyr::bind_rows()
n_outbreaks_all

# ============================================================================
# 1. Fixed-day restrictions on other networks and sizes
# ============================================================================
calendar_all <- dplyr::filter(policy_all, trigger_type == "calendar")

calendar_heatmap <- function(data, column, legend_title, breaks = NULL) {
  fill_scale <- if (is.null(breaks)) {
    scale_fill_viridis_c(name = legend_title, limits = c(0, 1), labels = scales::label_percent())
  } else {
    scale_fill_viridis_b(name = legend_title, limits = c(0, 1), breaks = breaks, labels = scales::label_percent())
  }
  ggplot(data, aes(calendar_t1, t2, fill = .data[[column]])) +
    geom_tile() +
    facet_grid(panel ~ r0, labeller = labeller(r0 = label_r0, panel = label_wrap_gen(14))) +
    fill_scale +
    labs(x = "Restriction start (day)", y = "Restriction length (days)") +
    theme_hubs() +
    theme(legend.position = "bottom", legend.key.width = grid::unit(1.6, "cm"),
          strip.text.y = element_text(size = 9))
}
# Short row labels for the SI calendar figures, in the row order shown.
panel_labels <- c(
  "N = 2,500" = "N = 2,500",
  "N = 5,000" = "N = 5,000",
  "Main (exponential, N = 10,000, k = 4)" = "Main",
  "N = 20,000" = "N = 20,000",
  "Rewire restriction" = "Rewire",
  "Poisson, matched R_eff" = "Poisson, matched",
  "Poisson, same restriction (k = 4)" = "Poisson, k = 4",
  "Power law" = "Power law",
  "Weaker restriction (k = 6)" = "k = 6",
  "Weaker restriction (k = 8)" = "k = 8"
)
calendar_pair <- function(variant_set, labels = panel_labels) {
  data <- dplyr::filter(calendar_all, variant %in% variant_set) |>
    dplyr::mutate(panel = factor(labels[as.character(variant)],
                                 levels = labels[variant_set])) |>
    droplevels()
  calendar_heatmap(data, "p_contained", "Contained (attack < 10%)") +
    calendar_heatmap(data, "p_second_wave", "Second wave", breaks = c(0.01, 0.05, 0.10, 0.25, 0.50, 0.75)) +
    plot_layout(ncol = 2) +
    plot_annotation(tag_levels = "A")
}
# Population size
size_labels <- panel_labels
size_labels["Main (exponential, N = 10,000, k = 4)"] <- "N = 10,000 (main)"
fig_calendar_size <- calendar_pair(size_variants, size_labels)
fig_calendar_size
ggsave("figures/figureS_trigger_calendar_size.png", fig_calendar_size, width = 14, height = 11, dpi = 300)
# Network structure, restriction mechanism, and restriction strength
fig_calendar_network <- calendar_pair(network_variants)
fig_calendar_network
ggsave("figures/figureS_trigger_calendar_network.png", fig_calendar_network, width = 14, height = 18, dpi = 300)

# For the text: latest start day that still contains 90% of large outbreaks
# (with some length up to 100 days), the length needed then, and the
# restriction length beyond which second waves stay below 10%.
calendar_summary <- calendar_all |>
  dplyr::group_by(variant, r0) |>
  dplyr::summarise(
    latest_start_90 = suppressWarnings(max(calendar_t1[p_contained >= TARGET_CONTAINMENT])),
    length_needed_at_latest = suppressWarnings(min(t2[p_contained >= TARGET_CONTAINMENT &
                                                        calendar_t1 == max(calendar_t1[p_contained >= TARGET_CONTAINMENT])])),
    shortest_at_day0 = suppressWarnings(min(t2[calendar_t1 == 0 & p_contained >= TARGET_CONTAINMENT])),
    max_t2_with_second_wave_10pct = suppressWarnings(max(t2[p_second_wave >= 0.10])),
    max_p_second_wave = max(p_second_wave),
    .groups = "drop"
  ) |>
  dplyr::mutate(dplyr::across(where(is.numeric), ~ ifelse(is.infinite(.x), NA_real_, .x)))
calendar_summary

# ============================================================================
# 2. Weaker restriction (mean degree 6) with sentinel triggers
# ============================================================================
weak_name <- "Weaker restriction (k = 6)"
weaker_name <- "Weaker restriction (k = 8)"
main_name <- "Main (exponential, N = 10,000, k = 4)"
strength_variants <- intersect(c(main_name, weak_name, weaker_name), variant_levels)
if (weak_name %in% variant_levels) {
  strength_data <- policy_all |>
    dplyr::filter(variant %in% strength_variants, trigger_type != "calendar",
                  threshold == REFERENCE_THRESHOLD, delay %in% c(0, 3, 7),
                  (trigger_type == "sentinel" & group_fraction == REFERENCE_GROUP_FRACTION) | trigger_type == "population") |>
    dplyr::mutate(strategy = label_strategy(strategy),
                  restriction = dplyr::case_when(variant == main_name ~ "Mean degree 4 (main)",
                                                 variant == weak_name ~ "Mean degree 6",
                                                 TRUE ~ "Mean degree 8"))

  strength_t60 <- dplyr::filter(strength_data, t2 == 60)
  strength_t60 <- dplyr::bind_cols(strength_t60,
                                   dplyr::select(wilson_ci(strength_t60$n_contained, strength_t60$n), lower, upper))
  # Bars, as in main-text Fig. 5; delays 0 and 3 days.
  strength_t60 <- dplyr::filter(strength_t60, delay %in% c(0, 3))
  fig_strength <- ggplot(strength_t60, aes(factor(r0), 100 * p_contained, fill = restriction)) +
    geom_col(position = position_dodge(width = 0.85), width = 0.8) +
    geom_errorbar(aes(ymin = 100 * lower, ymax = 100 * upper), position = position_dodge(width = 0.85), width = 0.25) +
    facet_grid(delay ~ strategy, labeller = labeller(delay = function(x) paste("Delay", x, "days"),
                                                     strategy = label_wrap_gen(16))) +
    scale_fill_manual(values = c("Mean degree 4 (main)" = "#D55E00", "Mean degree 6" = "#0072B2", "Mean degree 8" = "#009E73")) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.02))) +
    coord_cartesian(ylim = c(0, 100)) +
    labs(x = expression(R[0]), y = "Large outbreaks contained (%)", fill = NULL) +
    theme_hubs()
  fig_strength
  ggsave("figures/figureS_trigger_weaker_restriction.png", fig_strength, width = 10, height = 5.5, dpi = 300)

  strength_table <- strength_data |>
    dplyr::filter(t2 %in% c(30, 60, 90)) |>
    dplyr::select(restriction, r0, strategy, delay, t2, p_contained, p_second_wave, mean_attack) |>
    dplyr::arrange(r0, strategy, delay, t2, restriction)
  # Shortest restriction containing 90%, per restriction strength.
  strength_frontier <- purrr::map_dfr(strength_variants, function(v) {
    containment_frontier(summaries[[v]]$policy, TARGET_CONTAINMENT) |> dplyr::mutate(variant = v)
  }) |>
    dplyr::filter(trigger_type != "calendar", threshold == REFERENCE_THRESHOLD,
                  group_fraction %in% c(1, REFERENCE_GROUP_FRACTION)) |>
    dplyr::select(variant, r0, strategy, delay, min_t2_for_target, best_p_contained) |>
    dplyr::arrange(r0, strategy, delay, variant)
  # Restricted R_eff of every variant, for the text.
  weak_reff <- purrr::map_dfr(seq_len(nrow(variants)), function(i) {
    read_trigger_run(variants$stem[i], DATA_DIR)$replicates |>
      dplyr::group_by(r0) |>
      dplyr::summarise(mean_restricted_reff = mean(restricted_reff),
                       mean_cf_attack = mean(cf_attack_rate), .groups = "drop") |>
      dplyr::mutate(variant = variants$variant[i])
  })
} else {
  message("Weaker-restriction run not found yet: trigger_exponential_thin_n10000_kr6")
  strength_table <- tibble::tibble()
  strength_frontier <- tibble::tibble()
  weak_reff <- tibble::tibble()
}
strength_table
strength_frontier
weak_reff

# Sentinel start share and containment, reference setting, every variant.
variant_reference <- purrr::imap_dfr(summaries, function(s, name) {
  containment_frontier(s$policy, TARGET_CONTAINMENT) |>
    dplyr::left_join(s$detection |> dplyr::select(r0, dplyr::all_of(setting_cols), median_pop_frac_at_t1),
                     by = c("r0", setting_cols)) |>
    dplyr::mutate(variant = name)
}) |>
  dplyr::filter(trigger_type != "calendar", threshold == REFERENCE_THRESHOLD, delay %in% c(0, 3),
                group_fraction %in% c(1, REFERENCE_GROUP_FRACTION)) |>
  dplyr::select(variant, r0, strategy, delay, median_pop_frac_at_t1, min_t2_for_target, best_p_contained) |>
  dplyr::arrange(r0, strategy, delay, variant)
variant_reference

# ============================================================================
# 3. Containment cutoff: 5%, 10% (main), 20%
# ============================================================================
main_run <- read_trigger_run("trigger_exponential_thin_n10000", DATA_DIR)
cutoff_by_start <- purrr::map_dfr(c(0.05, 0.10, 0.20), function(cutoff) {
  message("Containment cutoff ", cutoff)
  summary <- if (cutoff == 0.10) summaries[[main_name]] else
    summarise_trigger_run(main_run, n_nodes = 10000, containment_threshold = cutoff)
  # The strategies collapse onto one curve (Fig 4), so pool them here.
  summary$by_start |>
    dplyr::group_by(r0, t2, start_bin) |>
    dplyr::summarise(mean_start_share = sum(mean_start_share * n) / sum(n),
                     n_contained = sum(n_contained), n = sum(n), .groups = "drop") |>
    dplyr::mutate(p_contained = n_contained / n, cutoff = cutoff)
})
cutoff_by_start <- dplyr::bind_cols(cutoff_by_start,
                                    dplyr::select(wilson_ci(cutoff_by_start$n_contained, cutoff_by_start$n), lower, upper)) |>
  dplyr::mutate(cutoff_label = factor(sprintf("Final attack < %g%%", 100 * cutoff),
                                      levels = sprintf("Final attack < %g%%", c(5, 10, 20))))

fig_cutoff <- ggplot(cutoff_by_start, aes(100 * mean_start_share, p_contained, color = cutoff_label, fill = cutoff_label)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.15, color = NA) +
  geom_line() +
  geom_point(size = 1) +
  geom_vline(aes(xintercept = 100 * cutoff, color = cutoff_label), linetype = "dashed", show.legend = FALSE) +
  facet_grid(t2 ~ r0, labeller = labeller(t2 = function(x) paste0(x, "-day restriction"), r0 = label_r0)) +
  scale_x_log10() +
  scale_color_manual(values = c("#56B4E9", "#D55E00", "#009E73"), aesthetics = c("colour", "fill")) +
  scale_y_continuous(labels = function(v) 100 * v) +
  labs(x = "Population already infected when the restriction starts (%)",
       y = "Large outbreaks contained (%)", color = "Contained if", fill = "Contained if") +
  theme_hubs()
fig_cutoff
ggsave("figures/figureS_trigger_cutoff.png", fig_cutoff, width = 11, height = 8, dpi = 300)

cutoff_table <- cutoff_by_start |>
  dplyr::filter(t2 == 60) |>
  dplyr::select(cutoff, r0, start_bin, n, p_contained, mean_start_share) |>
  dplyr::arrange(r0, start_bin, cutoff)
cutoff_table

# ============================================================================
# Save the key tables, for checking the numbers in the text
# ============================================================================
output_tables <- list(
  variants = variants,
  n_outbreaks = n_outbreaks_all,
  calendar_summary = calendar_summary,
  reff_and_attack = weak_reff,
  variant_reference = variant_reference,
  strength_frontier = strength_frontier,
  strength_table = strength_table,
  cutoff_table_t2_60 = cutoff_table
)
writeLines(
  unlist(purrr::imap(output_tables, function(tbl, name) {
    c(paste0("### ", name), capture.output(print(as.data.frame(tbl), digits = 4, max = 1e6)), "")
  })),
  "results/sensitivity_output.txt"
)
