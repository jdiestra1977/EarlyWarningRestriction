# ============================================================================
# Sentinel-triggered restrictions: main analysis
# (2026-10-09; v2 2026-10-12 -- thresholds as SHARES of the group)
#
# Question: when sentinels detect a large outbreak and that signal triggers
# a restriction, which sentinel strategy, group size, threshold, delay, and
# restriction length actually contain the outbreak -- and at what cost?
#
# Data: scripts/run_trigger.py -> data/processed/trigger_v2/
#   Main: N = 10,000, exponential network, thin restriction to mean degree 4.
#   Control: Poisson network, thin restriction matched in R_eff (k = 2.9).
#   Sensitivity: main model at N = 2,500 / 5,000 / 20,000.
#
# Definitions (agreed 2026-10-09/12):
#   large outbreak  >= 5% infected in the SAME outbreak's unrestricted run
#   contained       final attack rate < 10%
#   threshold       share of the sentinel group infected (population
#                   trigger: the same share of the whole population)
#   false alarm     the trigger fired in an outbreak that would have stayed
#                   small without any restriction
#   restriction start = trigger day + 1 + delay
#
# Produces:
#   data/processed/trigger_v2/summary_policy_<stem>.csv  (full table)
#   figures/figure_trigger_*.png
#   results/trigger_output.txt  (key tables, for checking the numbers in the text)
#
# Manuscript figures (2026-10-12):
#   Fig 1  figure_conceptual_R.png (R/figure_conceptual.R)  concept
#   Fig 2  figure_trigger_calendar.png            restriction on a fixed day
#   Fig 3  figure_trigger_start_share.png         when each trigger acts
#   Fig 4  figure_trigger_containment_by_start.png  the collapse
#   Fig 5  figure_trigger_containment.png         containment vs length
#   Fig 6  figure_trigger_network.png             exponential vs Poisson
#   SI     figure_trigger_frontier_R0_*.png
#
# Run top-to-bottom in RStudio, line by line. Summarising each run takes
# about a minute.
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
TARGET_CONTAINMENT <- 0.90          # "reliably contains" = 90% of large outbreaks
REFERENCE_GROUP_FRACTION <- 0.01    # 1% of the population monitored
REFERENCE_THRESHOLD <- 0.05         # restrict when 5% of the monitored group is infected
                                    # (perfect surveillance: 5% of the whole population)
strategy_levels <- c("most_connected", "random_acquaintance", "random", "population", "calendar")
strategy_labels <- c(most_connected = "Most connected", random_acquaintance = "Random acquaintance",
                     random = "Random", population = "Whole population (perfect)",
                     calendar = "Fixed calendar day")
label_strategy <- function(x) factor(x, levels = strategy_levels, labels = strategy_labels[strategy_levels])
label_share <- function(x) factor(sprintf("%g%%", 100 * x), levels = sprintf("%g%%", 100 * sort(unique(x))))
# One color per strategy in every figure (Okabe-Ito, colorblind safe).
strategy_colors <- c("Most connected" = "#D55E00", "Random acquaintance" = "#0072B2", "Random" = "#009E73",
                     "Whole population (perfect)" = "#CC79A7", "Fixed calendar day" = "#555555")
scale_strategy <- list(scale_color_manual(values = strategy_colors, aesthetics = c("colour", "fill")))
label_r0 <- function(x) paste("R0 =", x)

# ============================================================================
# 1. Main run
# ============================================================================
main_stem <- "trigger_exponential_thin_n10000"
main_run <- read_trigger_run(main_stem, DATA_DIR)
head(main_run$triggers)

main <- summarise_trigger_run(main_run, n_nodes = 10000)
main$n_outbreaks
head(main$policy)

readr::write_csv(main$policy, file.path(DATA_DIR, sprintf("summary_policy_%s.csv", main_stem)))

# --- When does each trigger act? (independent of delay; use delay = 0) -------
# The share of the population already infected when the restriction
# starts is what decides containment (see Figure C below).
start_table <- main$detection |>
  dplyr::filter(trigger_type != "calendar", delay == 0) |>
  dplyr::select(r0, strategy, group_fraction, group_size, threshold, p_detected,
                median_trigger_day, median_pop_frac_at_t1, median_hub_frac_at_trigger) |>
  dplyr::arrange(r0, group_fraction, threshold, strategy)
start_table

false_alarm_table <- main$false_alarm |>
  dplyr::filter(trigger_type != "calendar", delay == 0) |>
  dplyr::select(r0, strategy, group_fraction, threshold, n, p_triggered) |>
  dplyr::arrange(r0, strategy, group_fraction, threshold)
false_alarm_table

# --- Containment frontier: shortest restriction containing 90% ---------------
frontier <- containment_frontier(main$policy, target = TARGET_CONTAINMENT)
frontier_surveillance <- frontier |>
  dplyr::filter(trigger_type != "calendar") |>
  dplyr::select(r0, strategy, group_fraction, threshold, delay, min_t2_for_target, best_p_contained, t2_at_best) |>
  dplyr::arrange(r0, strategy, group_fraction, threshold, delay)
frontier_surveillance

frontier_calendar <- frontier |>
  dplyr::filter(trigger_type == "calendar") |>
  dplyr::select(r0, calendar_t1, min_t2_for_target, best_p_contained, t2_at_best) |>
  dplyr::arrange(r0, calendar_t1)
frontier_calendar

# --- Reference setting: 1% monitored, restrict at 5% of them infected --------
reference_policy <- main$policy |>
  dplyr::filter(
    (trigger_type == "sentinel" & group_fraction == REFERENCE_GROUP_FRACTION & threshold == REFERENCE_THRESHOLD) |
      (trigger_type == "population" & threshold == REFERENCE_THRESHOLD)
  ) |>
  dplyr::mutate(strategy = label_strategy(strategy))
reference_policy <- dplyr::bind_cols(
  reference_policy,
  dplyr::select(wilson_ci(reference_policy$n_contained, reference_policy$n), lower, upper)
)
head(reference_policy)

reference_table <- reference_policy |>
  dplyr::filter(t2 %in% c(10, 20, 30, 45, 60, 90)) |>
  dplyr::select(r0, strategy, delay, t2, p_contained, mean_attack, p_second_wave,
                mean_averted, averted_per_restriction_day) |>
  dplyr::arrange(r0, delay, t2, strategy)
reference_table

# --- Containment by share infected at the start ------------------------------
start_containment <- main$by_start |>
  dplyr::filter(n >= 20) |>
  dplyr::mutate(strategy = label_strategy(strategy))
start_containment <- dplyr::bind_cols(
  start_containment,
  dplyr::select(wilson_ci(start_containment$n_contained, start_containment$n), lower, upper)
)
start_containment_table <- start_containment |>
  dplyr::filter(t2 == 60) |>
  dplyr::select(r0, strategy, start_bin, n, p_contained, mean_start_share) |>
  dplyr::arrange(r0, start_bin, strategy)
start_containment_table

# ============================================================================
# Figures (main run)
# ============================================================================

# Figure 3: containment vs restriction length, reference setting. The
# 15-day delay is left out: no strategy contains more than 4% there,
# which the text states (2026-10-12).
fig_containment <- ggplot(dplyr::filter(reference_policy, delay != 15),
                          aes(t2, p_contained, color = strategy, fill = strategy)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.15, color = NA) +
  geom_line(linewidth = 0.8) +
  geom_hline(yintercept = TARGET_CONTAINMENT, linetype = "dotted") +
  facet_grid(delay ~ r0, labeller = labeller(delay = function(x) paste("Delay", x, "days"), r0 = label_r0)) +
  scale_strategy +
  scale_y_continuous(labels = function(v) 100 * v) +
  labs(
    x = "Restriction length (days)",
    y = "Large outbreaks contained (%)\n(final attack rate < 10%)",
    color = NULL, fill = NULL
  ) +
  theme_hubs()
fig_containment
ggsave("figures/figure_trigger_containment.png", fig_containment, width = 11, height = 9, dpi = 300)

# Figure B: shortest restriction containing 90% of large outbreaks, for
# every group size x threshold, one figure per R0.
for (r0_value in sort(unique(frontier_surveillance$r0))) {
  frontier_plot_data <- frontier_surveillance |>
    dplyr::filter(r0 == r0_value, strategy != "population") |>
    dplyr::mutate(
      strategy = label_strategy(strategy),
      group = label_share(group_fraction),
      share = label_share(threshold),
      label = ifelse(is.na(min_t2_for_target), ">100", as.character(min_t2_for_target))
    )
  fig_frontier <- ggplot(frontier_plot_data, aes(share, group, fill = min_t2_for_target)) +
    geom_tile() +
    geom_text(aes(label = label, color = !is.na(min_t2_for_target) & min_t2_for_target > 55), size = 3) +
    scale_color_manual(values = c(`TRUE` = "black", `FALSE` = "white"), guide = "none") +
    scale_fill_viridis_c(name = "Shortest restriction\ncontaining 90% (days)", limits = c(0, 100), na.value = "grey60") +
    facet_grid(strategy ~ delay, labeller = labeller(delay = function(x) paste("Delay", x, "days"))) +
    labs(
      x = "Threshold (% of sentinels infected)",
      y = "Number of sentinels (% of population)"
    ) +
    theme_hubs()
  print(fig_frontier)
  ggsave(sprintf("figures/figure_trigger_frontier_R0_%g.png", r0_value), fig_frontier, width = 11, height = 8, dpi = 300)
}

# Figure C: how much of the population is already infected when the
# restriction starts (delay 0), by strategy -- what the sentinels buy.
start_plot_data <- start_table |>
  dplyr::filter(r0 == 2.5) |>
  dplyr::mutate(strategy = label_strategy(strategy), share = label_share(threshold))
# Two group sizes: the reference (1%) and the largest (10%). The panels in
# between repeat the same ordering; 0.5% only adds rounding steps
# (thresholds of 1% and 2% are both one sentinel). (2026-10-12)
start_sentinels <- start_plot_data |>
  dplyr::filter(strategy != "Whole population (perfect)", group_fraction %in% c(0.01, 0.10)) |>
  dplyr::mutate(group = paste(label_share(group_fraction), "monitored"))
start_sentinels$group <- factor(start_sentinels$group, levels = unique(start_sentinels$group[order(start_sentinels$group_fraction)]))
# The perfect-surveillance line has no group size, so it is drawn in every panel.
start_population <- start_plot_data |>
  dplyr::filter(strategy == "Whole population (perfect)") |>
  dplyr::select(-group_fraction)
fig_start <- ggplot(start_sentinels, aes(share, 100 * median_pop_frac_at_t1, color = strategy, group = strategy)) +
  geom_line(data = start_population, linetype = "dashed") +
  geom_point(data = start_population) +
  geom_line() +
  geom_point() +
  facet_wrap(~ group, nrow = 1) +
  scale_y_log10() +
  scale_strategy +
  labs(x = "Threshold (% of sentinels infected)",
       y = "Population infected when the\nrestriction starts (%, median)",
       color = NULL) +
  theme_hubs()
fig_start
ggsave("figures/figure_trigger_start_share.png", fig_start, width = 9, height = 5, dpi = 300)

# Figure D: containment vs share infected at the start, all triggers
# pooled by strategy. If the curves coincide, strategies differ only in
# how early they act.
# 30- and 60-day restrictions only: the 90-day row repeats the 60-day row
# except at R0 = 3, which SI Fig. S10 shows. (2026-10-12)
fig_start_containment <- ggplot(dplyr::filter(start_containment, t2 %in% c(30, 60)),
                                aes(100 * mean_start_share, p_contained, color = strategy, fill = strategy)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.12, color = NA) +
  geom_line() +
  geom_point(size = 1) +
  # Contained = final attack below 10%, so a restriction starting beyond
  # this line cannot count as containment by definition.
  geom_vline(xintercept = 10, linetype = "dashed", color = "grey40") +
  facet_grid(t2 ~ r0, labeller = labeller(t2 = function(x) paste0(x, "-day restriction"), r0 = label_r0)) +
  scale_x_log10() +
  scale_strategy +
  scale_y_continuous(labels = function(v) 100 * v) +
  labs(x = "Population already infected when the restriction starts (%)",
       y = "Large outbreaks contained (%)", color = NULL, fill = NULL) +
  theme_hubs()
fig_start_containment
ggsave("figures/figure_trigger_containment_by_start.png", fig_start_containment, width = 11, height = 6, dpi = 300)

# Figure 1: restriction on a fixed calendar day, every start day x length.
# Containment, second waves, which wave is larger, and peak height.
calendar_grid <- main$policy |>
  dplyr::filter(trigger_type == "calendar") |>
  dplyr::mutate(
    # Which wave is larger is shown only where second waves are not rare
    # (at least 5% of large outbreaks), so panel C covers the same region
    # as the 5%-and-above bands of panel B. (2026-10-12: the earlier mask,
    # at least 10 outbreaks, kept cells with only 1.5-2.3% second waves,
    # which look like zero in B, so C seemed much larger than B.)
    p_second_larger = ifelse(p_second_wave >= 0.05, p_second_larger, NA_real_)
  )
calendar_panel <- function(column, legend_title, limits = c(0, 1), option = "viridis", breaks = NULL,
                           labels = scales::label_percent()) {
  # breaks: stepped color bands instead of a continuous scale, so small
  # but nonzero values stay visible.
  fill_scale <- if (is.null(breaks)) {
    scale_fill_viridis_c(name = legend_title, limits = limits, option = option, na.value = "grey85", oob = scales::squish,
                         labels = labels)
  } else {
    scale_fill_viridis_b(name = legend_title, limits = limits, option = option, na.value = "grey85", breaks = breaks,
                         labels = scales::label_percent())
  }
  ggplot(calendar_grid, aes(calendar_t1, t2, fill = .data[[column]])) +
    geom_tile() +
    facet_wrap(~ r0, nrow = 1, labeller = labeller(r0 = label_r0)) +
    fill_scale +
    labs(x = "Restriction start (day)", y = "Restriction length (days)") +
    theme_hubs() +
    # Tight margins so the four rows of Fig 2 sit close together (2026-11-06).
    theme(legend.position = "right", plot.margin = margin(2, 5, 2, 5))
}
fig_calendar <- calendar_panel("p_contained", "Contained\n(attack < 10%)") +
  calendar_panel("p_second_wave", "Second wave", breaks = c(0.01, 0.05, 0.10, 0.25, 0.50, 0.75)) +
  calendar_panel("p_second_larger", "Second peak\nlarger, given\na second wave", option = "magma") +
  calendar_panel("peak_ratio", "Highest peak vs\nno restriction", limits = c(0, 1.2), option = "cividis",
                 labels = ggplot2::waiver()) +
  plot_layout(ncol = 1) +
  plot_annotation(tag_levels = "A")
fig_calendar
ggsave("figures/figure_trigger_calendar.png", fig_calendar, width = 12, height = 11, dpi = 300)

# Waves on the calendar grid, for the text: for each R0, the restriction
# length beyond which a second wave becomes rare (< 10%) at any start day,
# and the start-day range where the second wave is larger than the first.
calendar_wave_table <- calendar_grid |>
  dplyr::filter(t2 %in% c(10, 20, 30, 45, 60, 90)) |>
  dplyr::select(r0, calendar_t1, t2, p_contained, p_second_wave, n_second_wave, p_second_larger,
                median_separation, peak_ratio, duration_ratio, mean_attack) |>
  dplyr::arrange(r0, t2, calendar_t1)
calendar_wave_table

calendar_wave_edges <- calendar_grid |>
  dplyr::group_by(r0) |>
  dplyr::summarise(
    max_t2_with_second_wave_10pct = suppressWarnings(max(t2[p_second_wave >= 0.10])),
    max_t1_with_second_wave_10pct_at_t2_10 = suppressWarnings(max(calendar_t1[t2 == 10 & p_second_wave >= 0.10])),
    min_t1_second_smaller_at_t2_10 = suppressWarnings(min(calendar_t1[t2 == 10 & !is.na(p_second_larger) & p_second_larger < 0.5])),
    .groups = "drop"
  )
calendar_wave_edges

# Waves under the reference sentinel policy (for the text and an SI table).
reference_wave_table <- reference_policy |>
  dplyr::filter(t2 %in% c(10, 20, 30, 45, 60, 90), delay %in% c(0, 3, 7)) |>
  dplyr::select(r0, strategy, delay, t2, p_contained, p_second_wave, n_second_wave, p_second_larger,
                median_separation, peak_ratio, duration_ratio) |>
  dplyr::arrange(r0, delay, t2, strategy)
reference_wave_table

# ============================================================================
# 2. Control: Poisson network, restriction matched in R_eff
# ============================================================================
poisson_stem <- "trigger_poisson_thin_n10000_kb11.5_kr2.9"
if (file.exists(file.path(DATA_DIR, sprintf("%s_replicates.parquet", poisson_stem)))) {
  poisson <- summarise_trigger_run(read_trigger_run(poisson_stem, DATA_DIR), n_nodes = 10000)
  network_comparison <- dplyr::bind_rows(
    containment_frontier(main$policy, TARGET_CONTAINMENT) |> dplyr::mutate(network = "Exponential (main)"),
    containment_frontier(poisson$policy, TARGET_CONTAINMENT) |> dplyr::mutate(network = "Poisson, matched")
  ) |>
    dplyr::filter(trigger_type != "calendar", group_fraction %in% c(1, REFERENCE_GROUP_FRACTION),
                  threshold == REFERENCE_THRESHOLD) |>
    dplyr::select(network, r0, strategy, delay, min_t2_for_target, best_p_contained) |>
    dplyr::arrange(r0, delay, strategy, network)
  network_start <- dplyr::bind_rows(
    main$detection |> dplyr::mutate(network = "Exponential (main)"),
    poisson$detection |> dplyr::mutate(network = "Poisson, matched")
  ) |>
    dplyr::filter(trigger_type != "calendar", delay == 0, threshold == REFERENCE_THRESHOLD) |>
    dplyr::select(network, r0, strategy, group_fraction, median_trigger_day, median_pop_frac_at_t1) |>
    dplyr::arrange(r0, group_fraction, strategy, network)
} else {
  message("Poisson control not found yet: ", poisson_stem)
  network_comparison <- tibble::tibble()
  network_start <- tibble::tibble()
}
network_comparison
network_start

# Figure 5: containment under the reference policy, exponential vs Poisson,
# for a 60-day restriction. The network is the compared factor (color),
# R0 is the condition (x).
if (exists("poisson") && nrow(network_comparison) > 0) {
  network_plot_data <- dplyr::bind_rows(
    main$policy |> dplyr::mutate(network = "Exponential (main)"),
    poisson$policy |> dplyr::mutate(network = "Poisson, matched")
  ) |>
    dplyr::filter(t2 == 60, delay %in% c(0, 3), threshold == REFERENCE_THRESHOLD,
                  (trigger_type == "sentinel" & group_fraction == REFERENCE_GROUP_FRACTION) |
                    trigger_type == "population") |>
    dplyr::mutate(strategy = label_strategy(strategy))
  network_plot_data <- dplyr::bind_cols(
    network_plot_data,
    dplyr::select(wilson_ci(network_plot_data$n_contained, network_plot_data$n), lower, upper)
  )
  # Bars: share contained (the quantity of interest), network as fill.
  fig_network <- ggplot(network_plot_data, aes(factor(r0), 100 * p_contained, fill = network)) +
    geom_col(position = position_dodge(width = 0.8), width = 0.75) +
    geom_errorbar(aes(ymin = 100 * lower, ymax = 100 * upper), position = position_dodge(width = 0.8), width = 0.25) +
    facet_grid(delay ~ strategy, labeller = labeller(delay = function(x) paste("Delay", x, "days"),
                                                     strategy = label_wrap_gen(16))) +
    scale_fill_manual(values = c("Exponential (main)" = "#D55E00", "Poisson, matched" = "#56B4E9")) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.02))) +
    coord_cartesian(ylim = c(0, 100)) +
    labs(x = expression(R[0]), y = "Large outbreaks contained (%)", fill = NULL) +
    theme_hubs()
  print(fig_network)
  ggsave("figures/figure_trigger_network.png", fig_network, width = 10, height = 5.5, dpi = 300)
  # The values plotted in Fig 5, for the text.
  network_bars <- network_plot_data |>
    dplyr::select(network, r0, strategy, delay, n, p_contained, lower, upper) |>
    dplyr::arrange(delay, r0, strategy, network)
} else {
  network_bars <- tibble::tibble()
}

# ============================================================================
# 3. Sensitivity to population size N
# ============================================================================
n_values <- c(2500, 5000, 10000, 20000)
size_runs <- purrr::map(n_values, function(n) {
  stem <- sprintf("trigger_exponential_thin_n%d", n)
  if (!file.exists(file.path(DATA_DIR, sprintf("%s_replicates.parquet", stem)))) {
    message("Not found yet: ", stem)
    return(NULL)
  }
  summary <- if (n == 10000) main else summarise_trigger_run(read_trigger_run(stem, DATA_DIR), n_nodes = n)
  containment_frontier(summary$policy, TARGET_CONTAINMENT) |>
    dplyr::left_join(summary$detection |> dplyr::select(r0, dplyr::all_of(setting_cols), median_trigger_day, median_pop_frac_at_t1),
                     by = c("r0", setting_cols)) |>
    dplyr::mutate(n_nodes = n)
})
size_sensitivity <- dplyr::bind_rows(size_runs) |>
  dplyr::filter(trigger_type != "calendar", group_fraction %in% c(1, REFERENCE_GROUP_FRACTION),
                threshold == REFERENCE_THRESHOLD) |>
  dplyr::select(n_nodes, r0, strategy, delay, median_trigger_day, median_pop_frac_at_t1, min_t2_for_target, best_p_contained) |>
  dplyr::arrange(r0, strategy, delay, n_nodes)
size_sensitivity

# ============================================================================
# Save the key tables, for checking the numbers in the text
# ============================================================================
output_tables <- list(
  n_outbreaks = main$n_outbreaks,
  start_share = start_table,
  false_alarms = false_alarm_table,
  frontier_surveillance = frontier_surveillance,
  frontier_calendar = frontier_calendar,
  reference_policy = reference_table,
  reference_waves = reference_wave_table,
  calendar_waves = calendar_wave_table,
  calendar_wave_edges = calendar_wave_edges,
  containment_by_start_t2_60 = start_containment_table,
  network_comparison = network_comparison,
  network_start = network_start,
  network_bars_t2_60 = network_bars,
  size_sensitivity = size_sensitivity
)
writeLines(
  unlist(purrr::imap(output_tables, function(tbl, name) {
    c(paste0("### ", name), capture.output(print(as.data.frame(tbl), digits = 4, max = 1e6)), "")
  })),
  "results/trigger_output.txt"
)
