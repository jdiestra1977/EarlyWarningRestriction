# Shared ggplot2 theme + palette, styled after the manuscript's original
# figures (grey facet strips, black-and-white base). Kept in one place so
# every figure uses the same look and the same color-to-value mapping.

theme_hubs <- function(base_size = 11) {
  ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(
      strip.background = ggplot2::element_rect(fill = "grey85", colour = NA),
      panel.grid.minor = ggplot2::element_blank(),
      legend.position = "bottom"
    )
}

# A colorblind-safe qualitative palette (Okabe-Ito), reused across figures
# so a given t2/beta value maps to a consistent color everywhere.
hubs_palette <- c("#E69A00", "#0073B3", "#009A80", "#CD9AB3", "#5AB3E6", "#F0E442")

# Display labels for the four manuscript epidemiological measures, and
# the column order they should appear in on Panel B's x-axis.
measure_labels <- c(
  duration = "Sim. time",
  epidemic_size = "Size of epidemic",
  peak_size = "Size of peak",
  time_of_peak = "Time of peak"
)

measure_factor <- function(x) {
  factor(x, levels = names(measure_labels), labels = unname(measure_labels))
}
