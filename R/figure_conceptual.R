# ============================================================================
# Conceptual figure: from sentinel choice to containment (2026-10-12)
#
# Candidate replacement for figures/conceptual_figure.png. NOT yet in the
# manuscript. Three panels:
#   A  a small heterogeneous network: most-connected sentinels (orange),
#      random sentinels (green), everyone else (grey); node size = degree
#   B  share of each sentinel group infected over time in one outbreak;
#      the dashed line is the alarm threshold, points mark the alarms
#   C  cumulative share of the population infected over time, one row per
#      alarm. Grey = no restriction. Open circle = alarm, filled circle =
#      restriction start (after the same delay), shaded band = restriction
#      of the SAME length in both rows, dotted line = share infected at the
#      start, dashed line = 10% containment cutoff.
#
# Curves are illustrative, from a deterministic SIR model, not simulation
# output:
#   - population: N = 1,000, R0 = 2.5, 7-day infectious period, one
#     initial case; during the restriction R_eff = 0.4
#   - 2026-11-09: N lowered from 10,000 and the restriction shortened from
#     60 to 35 days to remove dead space. The percentages are the same for
#     any N, but with fewer people the early-alarm outbreak dies out sooner,
#     so a shorter restriction still tells the same story
#   - the outbreak is treated as extinct once fewer than one person is
#     infectious after the restriction has started (in the stochastic
#     model small outbreaks die out; a deterministic one never does)
#   - share of a group infected: random sentinels = population share c(t);
#     most-connected sentinels = 1 - (1 - c(t))^K_HUB, the chance that at
#     least one of K_HUB contacts has been infected (a heuristic)
# With these values the most-connected alarm comes at about 1% of the
# population infected and the random one at about 5%, as in the paper,
# and the same 35-day restriction ends below the 10% cutoff after the
# early alarm and above it after the late alarm.
#
# No descriptive text inside the figure (titles, captions): only axis
# labels, facet strips, the legend, and panel tags. The description goes
# in the LaTeX caption.
#
# Output: figures/figure_conceptual_R.png (does not overwrite
# figures/conceptual_figure.png)
# Packages: ggplot2, patchwork, igraph
# ============================================================================

# --- Setup ------------------------------------------------------------------
# Run from the repository root (the folder that contains pyproject.toml).
# In RStudio, set the working directory there first, or set REPO_ROOT below.
REPO_ROOT <- getwd()
if (!file.exists(file.path(REPO_ROOT, "pyproject.toml"))) {
  stop("Set the working directory to the repository root (the folder with pyproject.toml).")
}
setwd(REPO_ROOT)

library(ggplot2)
library(patchwork)

source("R/R/theme.R")   # theme_hubs()

# Same colors as the strategies in the paper's figures.
COLORS <- c("Most-connected sentinels" = "#D55E00", "Random sentinels" = "#009E73",
            "Not monitored" = "grey75")

N <- 1000
R0 <- 2.5
GAMMA <- 1 / 7
R_EFF_RESTRICTED <- 0.4
THRESHOLD <- 0.05          # alarm when 5% of a sentinel group is infected
K_HUB <- 5                 # heuristic degree factor for most-connected sentinels
DELAY <- 3                 # days from alarm to restriction start
LENGTH <- 35               # restriction length (days), the same in both rows
CUTOFF <- 0.10             # containment: final attack rate below 10%
DT <- 0.05
T_MAX <- 200               # simulated days; panel C shows less (X_PAD below)
X_PAD <- 15                # days shown after the later restriction ends
X_LEAD_B <- 12             # days shown in B before the first alarm
X_TAIL_B <- 8              # days shown in B after the second alarm
X_LEAD_C <- 8              # days shown in C before the first alarm
Y_MAX_B <- 0.12            # top of the vertical axis in B
Y_MAX <- 0.16              # top of the vertical axis in C

# --- Deterministic SIR with an optional restriction --------------------------
# Returns cumulative share infected (1 - S) on a daily grid.
run_sir <- function(start = Inf, length = 0) {
  times <- seq(0, T_MAX, by = DT)
  s <- 1 - 1 / N; i <- 1 / N
  cum <- numeric(length(times))
  for (j in seq_along(times)) {
    t <- times[j]
    restricted <- t >= start && t < start + length
    beta <- (if (restricted) R_EFF_RESTRICTED else R0) * GAMMA
    new_inf <- beta * s * i * DT
    s <- s - new_inf
    i <- i + new_inf - GAMMA * i * DT
    if (t >= start && i * N < 1) i <- 0   # extinct
    cum[j] <- 1 - s
  }
  keep <- abs(times - round(times)) < DT / 2
  data.frame(day = round(times[keep]), cum = cum[keep])
}

# First time a curve reaches a level (linear interpolation).
first_crossing <- function(day, value, level) {
  j <- which(value >= level)[1]
  if (is.na(j) || j == 1) return(day[j])
  day[j - 1] + (level - value[j - 1]) * (day[j] - day[j - 1]) / (value[j] - value[j - 1])
}

unrestricted <- run_sir()

# --- Panel B data: share of each sentinel group infected ---------------------
groups <- rbind(
  data.frame(day = unrestricted$day, share = 1 - (1 - unrestricted$cum)^K_HUB, group = "Most-connected sentinels"),
  data.frame(day = unrestricted$day, share = unrestricted$cum, group = "Random sentinels")
)
alarms <- data.frame(
  group = c("Most-connected sentinels", "Random sentinels"),
  day = c(first_crossing(unrestricted$day, 1 - (1 - unrestricted$cum)^K_HUB, THRESHOLD),
          first_crossing(unrestricted$day, unrestricted$cum, THRESHOLD))
)
alarms$share <- THRESHOLD
alarms$start <- alarms$day + DELAY

# --- Panel C data: cumulative share infected under each alarm ----------------
scenarios <- do.call(rbind, lapply(seq_len(nrow(alarms)), function(k) {
  restricted <- run_sir(start = alarms$start[k], length = LENGTH)
  rbind(
    data.frame(day = unrestricted$day, cum = unrestricted$cum, curve = "No restriction", group = alarms$group[k]),
    data.frame(day = restricted$day, cum = restricted$cum, curve = "Restricted", group = alarms$group[k])
  )
}))
points_c <- data.frame(
  group = alarms$group,
  alarm_day = alarms$day,
  alarm_cum = approx(unrestricted$day, unrestricted$cum, alarms$day)$y,
  start_day = alarms$start,
  start_cum = approx(unrestricted$day, unrestricted$cum, alarms$start)$y
)
windows <- data.frame(group = alarms$group, xmin = alarms$start, xmax = alarms$start + LENGTH)

# Check that the illustration shows what it should: printed, not plotted.
final <- aggregate(cum ~ group, data = subset(scenarios, curve == "Restricted" & day == T_MAX), FUN = max)
print(alarms)
print(points_c)
print(final)   # at T_MAX: most-connected row should be below CUTOFF, random row above

# The shorter restriction must still (1) let the early-alarm outbreak die
# out before it ends, and (2) leave the late-alarm outbreak above the
# cutoff and growing again once it ends, within the days shown.
check <- do.call(rbind, lapply(seq_len(nrow(windows)), function(k) {
  r <- subset(scenarios, curve == "Restricted" & group == windows$group[k])
  at <- function(d) approx(r$day, r$cum, d)$y
  data.frame(group = windows$group[k],
             at_end = at(windows$xmax[k]),
             shown_end = at(max(windows$xmax) + X_PAD),
             at_T_MAX = at(T_MAX))
}))
print(check)
ok <- with(check,
  shown_end[group == "Most-connected sentinels"] < CUTOFF &&
  abs(at_T_MAX - shown_end)[group == "Most-connected sentinels"] < 1e-3 &&
  at_end[group == "Random sentinels"] > CUTOFF &&
  shown_end[group == "Random sentinels"] - at_end[group == "Random sentinels"] > 0.005)
if (!ok) warning("The illustration no longer shows containment after the early alarm and regrowth after the late one. Adjust LENGTH or N.")

# --- Panel A: network --------------------------------------------------------
set.seed(7)
g <- igraph::sample_pa(40, power = 1, m = 2, directed = FALSE)
deg <- igraph::degree(g)
hubs <- order(deg, decreasing = TRUE)[1:3]
random_sentinels <- sample(setdiff(seq_along(deg), hubs), 3)
role <- rep("Not monitored", length(deg))
role[hubs] <- "Most-connected sentinels"
role[random_sentinels] <- "Random sentinels"
xy <- igraph::layout_with_fr(g)
nodes <- data.frame(x = xy[, 1], y = xy[, 2], degree = deg,
                    role = factor(role, levels = names(COLORS)))
edge_list <- igraph::as_edgelist(g, names = FALSE)
edges <- data.frame(x = xy[edge_list[, 1], 1], y = xy[edge_list[, 1], 2],
                    xend = xy[edge_list[, 2], 1], yend = xy[edge_list[, 2], 2])

panel_a <- ggplot() +
  geom_segment(data = edges, aes(x, y, xend = xend, yend = yend), color = "grey70", linewidth = 0.4) +
  geom_point(data = nodes, aes(x, y, size = degree, fill = role), shape = 21, color = "grey30", stroke = 0.3) +
  scale_fill_manual(values = COLORS, name = NULL) +
  scale_size(range = c(1.3, 5), guide = "none") +
  # Extra space below the network for the legend, which sits INSIDE the
  # panel. patchwork aligns panel areas, so network + legend span the
  # same height as the plots in B and C instead of hanging below them.
  scale_y_continuous(expand = expansion(mult = c(0.30, 0.02))) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.02))) +
  theme_void() +
  theme(legend.position = "inside",
        legend.position.inside = c(0.5, 0),
        legend.justification = c(0.5, 0),
        legend.text = element_text(size = 9),
        legend.key.height = grid::unit(11, "pt"),
        legend.key.spacing.y = grid::unit(1, "pt"),
        legend.margin = margin(0, 0, 0, 0),
        legend.background = element_blank()) +
  guides(fill = guide_legend(override.aes = list(size = 3), nrow = 3))

# --- Panel B: share of each sentinel group infected --------------------------
x_lim_b <- c(max(0, min(alarms$day) - X_LEAD_B), max(alarms$day) + X_TAIL_B)
panel_b <- ggplot(groups, aes(day, share, color = group)) +
  geom_hline(yintercept = THRESHOLD, linetype = "dashed", color = "grey40") +
  geom_segment(data = alarms, aes(x = day, xend = day, y = -Inf, yend = share, color = group), linetype = "dotted") +
  geom_line(linewidth = 1) +
  geom_point(data = alarms, aes(day, share, color = group), size = 3.5) +
  scale_color_manual(values = COLORS, guide = "none") +
  scale_x_continuous(breaks = NULL, expand = expansion(mult = c(0, 0.02))) +
  scale_y_continuous(breaks = NULL, expand = expansion(mult = c(0, 0.02))) +
  coord_cartesian(xlim = x_lim_b, ylim = c(0, Y_MAX_B)) +
  labs(x = "Time", y = "Percentage of sentinels infected") +
  theme_hubs() +
  theme(panel.grid = element_blank())

# --- Panel C: cumulative share of the population infected ---------------------
panel_c <- ggplot(scenarios) +
  geom_rect(data = windows, aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf, fill = group), alpha = 0.12) +
  geom_hline(yintercept = CUTOFF, linetype = "dashed", color = "grey40") +
  geom_line(data = subset(scenarios, curve == "No restriction"), aes(day, cum), color = "grey60", linewidth = 0.8) +
  geom_line(data = subset(scenarios, curve == "Restricted"), aes(day, cum, color = group), linewidth = 1) +
  geom_segment(data = points_c, aes(x = -Inf, xend = start_day, y = start_cum, yend = start_cum, color = group),
               linetype = "dotted") +
  geom_point(data = points_c, aes(alarm_day, alarm_cum, color = group), shape = 21, fill = "white", size = 3.5, stroke = 1.2) +
  geom_point(data = points_c, aes(start_day, start_cum, color = group), size = 3.5) +
  facet_grid(group ~ .) +
  scale_color_manual(values = COLORS, guide = "none") +
  scale_fill_manual(values = COLORS, guide = "none") +
  scale_x_continuous(breaks = NULL, expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(breaks = CUTOFF, labels = "10%", expand = expansion(mult = c(0, 0.02))) +
  coord_cartesian(xlim = c(max(0, min(alarms$day) - X_LEAD_C), max(windows$xmax) + X_PAD), ylim = c(0, Y_MAX)) +
  labs(x = "Time", y = "Percentage of population infected") +
  theme_hubs() +
  theme(panel.grid = element_blank())

# --- Assemble ----------------------------------------------------------------
figure <- (panel_a | panel_b | panel_c) +
  plot_layout(widths = c(0.75, 1, 1.1)) +
  plot_annotation(tag_levels = "A")
figure

ggsave("figures/figure_conceptual_R.png", figure, width = 12, height = 4.6, dpi = 300)
