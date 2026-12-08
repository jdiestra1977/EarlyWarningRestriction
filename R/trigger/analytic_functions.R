# ============================================================================
# Shared formulas for the analytical approximations (2026-10-13)
#
# Sourced by R/trigger/analytic_sentinel_size.R. The containment formulas
# are the same as in R/trigger/analytic_check.R (which keeps its own copy,
# unchanged, because it has already been run); here the population size
# and infectious period are arguments instead of globals.
#
# Containment (see analytic_check.R for the derivation):
#   containment_curve()    P(contained) as a function of the share infected
#                          at the restriction start
# Sentinel alarm (edge-based approximation for configuration-model
# networks, Miller and Volz): a person with k contacts is still
# susceptible with probability theta^k, with theta shared by everyone.
#   degree_pmf()           degree distribution used by the simulator
#   group_pmf()            degree distribution of a sentinel group
#   alarm_cdf()            P(alarm has happened) as a function of the
#                          share of the population infected
# ============================================================================

# --- Containment ----------------------------------------------------------------
transmission_weights <- function(beta, d) {
  w <- (1 - beta)^(0:(d - 1)) * beta
  w / sum(w)
}

# Daily growth factor: root of sum_k r0 w_k lambda^-k = 1.
growth_factor <- function(r0, w) {
  stats::uniroot(function(l) sum(r0 * w * l^(-seq_along(w))) - 1,
                 lower = 1 + 1e-9, upper = r0 + 1, tol = 1e-12)$root
}

# Share of the cumulative infected with age a = 0..d-1 in exponential growth.
age_shares <- function(lambda, d) lambda^(-(0:(d - 1))) * (1 - 1 / lambda)

# Expected (cumulative at start + infections during an L-day restriction)
# per unit cumulative share at the start.
size_multiplier <- function(c_a, w, r_restricted, L) {
  d <- length(w)
  n <- c_a
  total_new <- 0
  for (s in seq_len(L)) {
    new <- sum(n * r_restricted * w)
    total_new <- total_new + new
    n <- c(new, n[-d])
  }
  1 + total_new
}

# Ultimate extinction probabilities by age for the unrestricted process
# (Poisson offspring, reproduction number r).
stationary_extinction <- function(r, w) {
  e0 <- if (r <= 1.001) 1 else
    stats::uniroot(function(e) e - exp(-r * (1 - e)), lower = 0, upper = 1 - 1e-9, tol = 1e-12)$root
  tail_w <- rev(cumsum(rev(w)))
  exp(-r * (1 - e0) * tail_w)
}

# Probability that the chain of a person aged a at the restriction start
# never takes off: L restricted days, then reproduction number r_post.
chain_extinction <- function(w, r_restricted, r_post, L) {
  e <- stationary_extinction(r_post, w)
  for (s in rev(seq_len(L))) {
    e <- exp(-r_restricted * w * (1 - e[1])) * c(e[-1], 1)
  }
  e
}

# P(contained) on a grid of start shares z.
containment_curve <- function(z, n_nodes, d, r0, beta, r_restricted, lambda, L, cutoff) {
  w <- transmission_weights(beta, d)
  c_a <- age_shares(lambda, d)
  m <- size_multiplier(c_a, w, r_restricted, L)
  p_ext <- vapply(z, function(zz) {
    e <- chain_extinction(w, r_restricted, r0 * max(0, 1 - zz * m), L)
    exp(n_nodes * zz * sum(c_a * log(e)))
  }, numeric(1))
  tibble::tibble(start_share = z, p_extinct = p_ext,
                 p_contained = ifelse(z * m < cutoff, p_ext, 0), m_L = m)
}

# --- Degree distributions --------------------------------------------------------
# Same distributions as src/hubsim/networks.py (before multi-edges and
# self-loops are removed, which lowers the largest degrees a little).
degree_pmf <- function(distribution, mean_degree, n_nodes, exponent = 2.1) {
  if (distribution == "exponential") {
    k <- 2:300
    p <- exp(-(k - 1) / mean_degree)
  } else if (distribution == "poisson") {
    k <- 0:stats::qpois(1 - 1e-12, mean_degree)
    p <- stats::dpois(k, mean_degree)
  } else if (distribution == "powerlaw") {
    # Continuous Pareto(x_min, exponent) rounded to integers, clipped to
    # 1..n_nodes - 1.
    x_min <- mean_degree * (exponent - 1) / exponent
    survival <- function(x) ifelse(x <= x_min, 1, (x_min / x)^exponent)
    k <- 1:(n_nodes - 1)
    upper <- ifelse(k == n_nodes - 1, Inf, k + 0.5)
    p <- survival(pmax(k - 0.5, x_min)) - ifelse(is.infinite(upper), 0, survival(upper))
    p[k - 0.5 < x_min & k + 0.5 <= x_min] <- 0
  } else {
    stop("Unknown distribution: ", distribution)
  }
  keep <- p > 0
  tibble::tibble(k = k[keep], p = p[keep] / sum(p[keep]))
}

# Degree distribution of a sentinel group.
#   most_connected       top `fraction` of the distribution
#   random_acquaintance  a random neighbour of a random person: k p_k / <k>
#   random               the population
group_pmf <- function(pmf, strategy, fraction) {
  if (strategy == "most_connected") {
    o <- order(pmf$k, decreasing = TRUE)
    p <- pmf$p[o]
    before <- cumsum(p) - p
    take <- pmin(p, pmax(0, fraction - before))
    g <- numeric(nrow(pmf))
    g[o] <- take / sum(take)
    g
  } else if (strategy == "random_acquaintance") {
    pmf$k * pmf$p / sum(pmf$k * pmf$p)
  } else if (strategy == "random") {
    pmf$p
  } else {
    stop("Unknown strategy: ", strategy)
  }
}

# Grid of theta and the population share infected at each theta, ordered
# by increasing share. theta_powers is reused for every group.
theta_grid <- function(pmf, n_points = 1000) {
  theta <- 1 - 10^seq(-9, log10(0.999), length.out = n_points)
  theta_powers <- exp(outer(log(theta), pmf$k))          # n_points x length(k)
  z <- 1 - as.vector(theta_powers %*% pmf$p)
  o <- order(z)
  list(theta = theta[o], z = z[o], theta_powers = theta_powers[o, , drop = FALSE])
}

# P(at least `cases` of `size` group members infected) at each grid point:
# members are infected independently with the group's mean probability.
alarm_cdf <- function(grid, g, size, cases) {
  q <- 1 - as.vector(grid$theta_powers %*% g)
  stats::pbinom(cases - 1, size, pmin(pmax(q, 0), 1), lower.tail = FALSE)
}

# Share at which a nondecreasing CDF reaches `prob` (interpolated in log
# share). NA if it never does.
cdf_quantile <- function(z, cdf, prob) {
  i <- which(cdf >= prob)
  if (length(i) == 0) return(NA_real_)
  i <- i[1]
  if (i == 1) return(z[1])
  lz <- log10(z)
  10^(lz[i - 1] + (prob - cdf[i - 1]) * (lz[i] - lz[i - 1]) / (cdf[i] - cdf[i - 1]))
}

# First share (moving up) at which a decreasing curve falls below `level`,
# interpolated in log share. -Inf = below at the lower edge; NA = never.
crossing_share <- function(x, p, level) {
  i <- which(p < level)
  if (length(i) == 0) return(NA_real_)
  i <- i[1]
  if (i == 1) return(-Inf)
  10^(x[i - 1] + (level - p[i - 1]) * (x[i] - x[i - 1]) / (p[i] - p[i - 1]))
}
