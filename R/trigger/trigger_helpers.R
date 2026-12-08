# Helpers for the sentinel-triggered restriction analysis (2026-10-09).
# Sourced by R/trigger/analysis_trigger.R -- the figure and table assembly
# stays in that flat script; only the heavy data reshaping lives here.
#
# Data: scripts/run_trigger.py writes three tables per run (see
# src/hubsim/trigger_sweep.py):
#   replicates  one row per (r0, replicate): counterfactual outcome, large flag
#   triggers    one row per (r0, replicate, trigger setting): trigger day, t1
#   outcomes    one row per simulated (r0, replicate, t1, t2), large outbreaks only
#
# A restricted outcome is missing from `outcomes` when the trigger never
# fired, or when the restriction would have started after the outbreak had
# already ended. In both cases the restriction cannot change anything, so
# the counterfactual outcome is used.

read_trigger_run <- function(stem, data_dir = "data/processed/trigger_v2") {
  read <- function(part) arrow::read_parquet(file.path(data_dir, sprintf("%s_%s.parquet", stem, part)))
  list(replicates = read("replicates"), triggers = read("triggers"), outcomes = read("outcomes"))
}

# Bins for the share of the population already infected when the
# restriction starts.
start_share_breaks <- c(0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 1)

# Columns identifying one surveillance/policy setting. For calendar
# triggers the restriction start day itself is the setting.
setting_cols <- c("trigger_type", "strategy", "group_fraction", "group_size", "threshold", "delay", "calendar_t1")

# Summaries for one run, one R0 at a time (keeps memory bounded: each R0
# expands to roughly n_large_outbreaks x 341 settings x 20 lengths rows).
#
# Returns a list of five tables:
#   policy     per setting x t2, over LARGE outbreaks: containment, attack
#              rate, second waves (how often, which is larger, how far
#              apart), peak height and duration relative to no restriction,
#              infections averted, restriction days
#   detection  per setting, over LARGE outbreaks: share detected, timing
#   false_alarm per setting, over SMALL outbreaks: share that still
#              triggered a restriction
#   n_outbreaks per r0: large and small counts
#   by_start   containment by share of the population already infected
#              when the restriction started (t2 = 30, 60, 90)
summarise_trigger_run <- function(run, n_nodes, t2_values = seq(5, 100, 5), containment_threshold = 0.10) {
  replicates <- run$replicates
  triggers <- run$triggers |>
    dplyr::mutate(
      t1 = as.numeric(t1),
      calendar_t1 = ifelse(trigger_type == "calendar", t1, NA_real_)
    )
  outcomes <- run$outcomes |> dplyr::mutate(t1 = as.numeric(t1), t2 = as.numeric(t2))

  per_r0 <- lapply(sort(unique(replicates$r0)), function(r0_value) {
    large_reps <- replicates |>
      dplyr::filter(r0 == r0_value, large_outbreak) |>
      dplyr::select(replicate, cf_attack_rate, cf_second_wave, cf_second_peak_larger,
                    cf_peak_separation_days, cf_peak_prevalence, cf_duration, cf_end_day)
    trig <- dplyr::filter(triggers, r0 == r0_value)
    trig_large <- dplyr::inner_join(trig, large_reps, by = "replicate")
    trig_small <- dplyr::anti_join(trig, large_reps, by = "replicate")

    # Keep only what the policy summary needs before expanding to every
    # restriction length (~4 million rows per R0 at 1,000 replicates).
    expanded <- trig_large |>
      dplyr::select(dplyr::all_of(setting_cols), replicate, t1, pop_frac_at_t1, cf_attack_rate, cf_second_wave,
                    cf_second_peak_larger, cf_peak_separation_days, cf_peak_prevalence, cf_duration) |>
      dplyr::cross_join(tibble::tibble(t2 = as.numeric(t2_values))) |>
      dplyr::left_join(
        dplyr::filter(outcomes, r0 == r0_value) |>
          dplyr::select(replicate, t1, t2, attack_rate, second_wave, second_peak_larger,
                        peak_separation_days, peak_prevalence, duration),
        by = c("replicate", "t1", "t2")
      ) |>
      dplyr::mutate(
        # A row with no restricted outcome is the counterfactual itself
        # (never triggered, or restriction after the outbreak ended).
        simulated = !is.na(attack_rate),
        attack = dplyr::coalesce(attack_rate, cf_attack_rate),
        wave2 = dplyr::coalesce(second_wave, cf_second_wave),
        wave2_larger = ifelse(simulated, second_peak_larger, cf_second_peak_larger),
        separation = ifelse(simulated, peak_separation_days, cf_peak_separation_days),
        peak = dplyr::coalesce(peak_prevalence, cf_peak_prevalence),
        duration_days = dplyr::coalesce(as.numeric(duration), as.numeric(cf_duration)),
        averted = cf_attack_rate - attack,
        restriction_days = ifelse(is.na(t1), 0, t2),
        contained = attack < containment_threshold
      )

    policy <- expanded |>
      dplyr::group_by(dplyr::across(dplyr::all_of(setting_cols)), t2) |>
      dplyr::summarise(
        n = dplyr::n(),
        n_contained = sum(contained),
        p_contained = mean(contained),
        mean_attack = mean(attack),
        se_attack = stats::sd(attack) / sqrt(dplyr::n()),
        p_second_wave = mean(wave2),
        n_second_wave = sum(wave2),
        # Waves (peak detection on daily prevalence; see Methods). Among
        # outbreaks with a second wave: how often it is the larger one, and
        # how far apart the two peaks are.
        p_second_larger = ifelse(sum(wave2) > 0, mean(wave2_larger[wave2]), NA_real_),
        median_separation = ifelse(sum(wave2) > 0, stats::median(separation[wave2]), NA_real_),
        # Highest peak and total duration, relative to the same outbreaks
        # left unrestricted (ratio of means).
        mean_peak = mean(peak),
        peak_ratio = mean(peak) / mean(cf_peak_prevalence),
        duration_ratio = mean(duration_days) / mean(as.numeric(cf_duration)),
        mean_averted = mean(averted),
        mean_restriction_days = mean(restriction_days),
        .groups = "drop"
      ) |>
      dplyr::mutate(
        r0 = r0_value,
        # Infections averted per day of restriction imposed, over all large
        # outbreaks (detection failures add neither).
        averted_per_restriction_day = ifelse(mean_restriction_days > 0,
                                             n_nodes * mean_averted / mean_restriction_days, NA_real_)
      )

    # Containment as a function of how much of the population was already
    # infected when the restriction started, for long restrictions. If
    # strategies differ only in how early they act, their curves coincide.
    by_start <- expanded |>
      dplyr::filter(t2 %in% c(30, 60, 90), !is.na(t1)) |>
      dplyr::mutate(
        start_share = dplyr::coalesce(pop_frac_at_t1, 0),  # calendar t1 = 0: nobody yet
        start_bin = cut(start_share, start_share_breaks, include.lowest = TRUE, right = FALSE)
      ) |>
      dplyr::group_by(trigger_type, strategy, t2, start_bin) |>
      dplyr::summarise(n = dplyr::n(), n_contained = sum(contained), p_contained = mean(contained),
                       mean_start_share = mean(start_share), .groups = "drop") |>
      dplyr::mutate(r0 = r0_value)

    detection <- trig_large |>
      dplyr::group_by(dplyr::across(dplyr::all_of(setting_cols))) |>
      dplyr::summarise(
        n = dplyr::n(),
        p_detected = mean(!is.na(t1)),
        median_trigger_day = stats::median(trigger_day, na.rm = TRUE),
        median_t1 = stats::median(t1, na.rm = TRUE),
        median_pop_frac_at_trigger = stats::median(pop_frac_at_trigger, na.rm = TRUE),
        median_hub_frac_at_trigger = stats::median(hub_frac_at_trigger, na.rm = TRUE),
        median_pop_frac_at_t1 = stats::median(pop_frac_at_t1, na.rm = TRUE),
        .groups = "drop"
      ) |>
      dplyr::mutate(r0 = r0_value)

    false_alarm <- trig_small |>
      dplyr::group_by(dplyr::across(dplyr::all_of(setting_cols))) |>
      dplyr::summarise(n = dplyr::n(), p_triggered = mean(!is.na(t1)), .groups = "drop") |>
      dplyr::mutate(r0 = r0_value)

    n_outbreaks <- tibble::tibble(
      r0 = r0_value,
      n_large = nrow(large_reps),
      n_small = dplyr::n_distinct(trig_small$replicate)
    )

    list(policy = policy, detection = detection, false_alarm = false_alarm, n_outbreaks = n_outbreaks,
         by_start = by_start)
  })

  lapply(c(policy = "policy", detection = "detection", false_alarm = "false_alarm", n_outbreaks = "n_outbreaks",
           by_start = "by_start"),
         function(part) dplyr::bind_rows(lapply(per_r0, `[[`, part)))
}

# Shortest restriction reaching a target containment probability, per
# setting. NA = not reached by any length in the grid.
containment_frontier <- function(policy, target = 0.90) {
  policy |>
    dplyr::group_by(r0, dplyr::across(dplyr::all_of(setting_cols))) |>
    dplyr::summarise(
      min_t2_for_target = suppressWarnings(min(t2[p_contained >= target])),
      best_p_contained = max(p_contained),
      t2_at_best = t2[which.max(p_contained)],
      .groups = "drop"
    ) |>
    dplyr::mutate(min_t2_for_target = ifelse(is.infinite(min_t2_for_target), NA_real_, min_t2_for_target))
}
