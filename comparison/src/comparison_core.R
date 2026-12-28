## Cross-method comparison of CONOP, HORSE, UAM, AEO and RASC outputs.

PRIMARY_SOLUTIONS <- c("CONOP", "HORSE", "UAM", "AEO", "RASC_ranked")
ALL_SOLUTIONS <- c("CONOP", "HORSE", "UAM", "AEO", "RASC_ranked", "RASC_scaled")
METHODS <- c("CONOP", "HORSE", "UAM", "AEO", "RASC")
SOLUTION_LABELS <- list(
  CONOP = "CONOP",
  HORSE = "HORSE",
  UAM = "UAM",
  AEO = "AEO",
  RASC_ranked = "RASC (ranked)",
  RASC_scaled = "RASC (scaled)"
)
SCORE_DESCRIPTIONS <- list(
  CONOP = "CONOP best-sequence position (0 oldest .. M-1 youngest)",
  HORSE = "HORSE best horizon-sequence position of first/last observed horizon",
  UAM = "UAM first_UA for FAD and last_UA for LAD (1 oldest .. n_UA youngest)",
  AEO = "AEO event_sequence position (FAE/LAE scan output)",
  RASC_ranked = "RASC ranked optimum sequence position",
  RASC_scaled = "RASC probit-scaled sequence rank position"
)


run_dirs <- function(root, tag, dirs = NULL) {
  if (!is.null(dirs)) return(dirs)
  list(
    CONOP = file.path(root, "example", "results", paste0("conop_example_", tag)),
    HORSE = file.path(root, "example", "results", paste0("horse_example_", tag)),
    UAM = file.path(root, "example", "results", paste0("uam_example_", tag)),
    AEO = file.path(root, "example", "results", paste0("aeo_example_", tag)),
    RASC = file.path(root, "example", "results", paste0("rasc_example_", tag))
  )
}


read_table <- function(path) {
  read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}


read_json_relaxed <- function(path) {
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  txt <- gsub("\\bNaN\\b", "null", txt, perl = TRUE)
  txt <- gsub("\\b-?Infinity\\b", "null", txt, perl = TRUE)
  jsonlite::fromJSON(txt, simplifyVector = FALSE)
}


normalize_score <- function(raw) {
  r <- rank(raw, ties.method = "average")
  (r - 1) / (length(raw) - 1)
}


event_encoding_ok <- function(event_ids, event_types, taxon_indices, T) {
  if (length(event_ids) != 2L * T) return(FALSE)
  eids <- as.integer(event_ids)
  if (!all(sort(eids) == 0:(2L * T - 1L))) return(FALSE)
  ev_type <- ifelse(eids %% 2L == 0L, "FAD", "LAD")
  all(ev_type == as.character(event_types)) && all(eids %/% 2L == as.integer(taxon_indices))
}


load_method_scores <- function(root, tag, dirs = NULL) {
  dirs <- run_dirs(root, tag, dirs = dirs)
  conop <- dirs$CONOP

  bs <- read_table(file.path(conop, "tables", "best_sequence.csv"))
  taxa <- unique(bs[, c("taxon_index", "taxon")])
  taxa <- taxa[order(taxa$taxon_index), , drop = FALSE]
  rownames(taxa) <- NULL
  T <- nrow(taxa)
  M <- 2L * T
  if (!all(as.integer(taxa$taxon_index) == 0:(T - 1L))) {
    stop("taxon_index must be 0..T-1")
  }
  taxon_names <- as.character(taxa$taxon)

  observed <- read_table(file.path(conop, "tables", "local_ranges_adjusted.csv"))
  observed <- observed[, c("section_id", "taxon_index", "taxon",
                           "obs_base_horizon", "obs_top_horizon"), drop = FALSE]
  observed$section_id <- as.character(observed$section_id)
  observed$taxon_index <- as.integer(observed$taxon_index)
  observed$taxon <- as.character(observed$taxon)
  if (!all(observed$taxon_index %in% 0:(T - 1L))) {
    stop("observed taxon_index out of range")
  }

  raw <- list()
  raw_kind <- list()

  ## CONOP
  bs_eids <- as.integer(bs$event_id)
  if (!event_encoding_ok(bs_eids, bs$event_type, bs$taxon_index, T)) {
    stop("CONOP event encoding check failed")
  }
  pos <- numeric(M)
  pos[bs_eids + 1L] <- as.numeric(bs$position)
  raw$CONOP <- pos
  raw_kind$CONOP <- "position_2T"

  ## HORSE: one row per taxon, FAD/LAD horizon positions in best horizon sequence
  h <- read_table(file.path(dirs$HORSE, "tables", "event_sequence_from_horizons.csv"))
  if (!setequal(as.character(h$taxon), taxon_names)) {
    stop("HORSE taxon set mismatch")
  }
  h <- h[match(taxon_names, as.character(h$taxon)), , drop = FALSE]
  pos <- numeric(M)
  pos[seq(1L, M, by = 2L)] <- as.numeric(h$FAD_position)
  pos[seq(2L, M, by = 2L)] <- as.numeric(h$LAD_position)
  bhs <- read_table(file.path(dirs$HORSE, "tables", "best_horizon_sequence.csv"))
  if (!(max(as.integer(bhs$position)) + 1L == nrow(bhs) && nrow(bhs) > 1L)) {
    stop("HORSE horizon sequence is not a permutation")
  }
  raw$HORSE <- pos
  raw_kind$HORSE <- "horizon_position"

  ## UAM: first_UA for FAD, last_UA for LAD
  u <- read_table(file.path(dirs$UAM, "tables", "taxon_ua_ranges.csv"))
  if (!setequal(as.character(u$taxon), taxon_names)) {
    stop("UAM taxon set mismatch")
  }
  u <- u[match(taxon_names, as.character(u$taxon)), , drop = FALSE]
  in_any <- tolower(as.character(u$in_any_UA)) == "true"
  if (!all(in_any)) stop("UAM in_any_UA is not all true")
  ua <- read_table(file.path(dirs$UAM, "tables", "unitary_associations.csv"))
  if (nrow(ua) < 1L) stop("UAM has no unitary associations")
  pos <- numeric(M)
  pos[seq(1L, M, by = 2L)] <- as.numeric(u$first_UA)
  pos[seq(2L, M, by = 2L)] <- as.numeric(u$last_UA)
  if (!all(pos[seq(1L, M, by = 2L)] <= pos[seq(2L, M, by = 2L)])) {
    stop("UAM first_UA must be <= last_UA")
  }
  raw$UAM <- pos
  raw_kind$UAM <- "UA_index"

  ## AEO
  a <- read_table(file.path(dirs$AEO, "tables", "event_sequence.csv"))
  if (!event_encoding_ok(a$event_id, a$event_type, a$taxon_index, T)) {
    stop("AEO event encoding check failed")
  }
  if (!all(taxon_names[as.integer(a$taxon_index) + 1L] == as.character(a$taxon))) {
    stop("AEO taxon names do not match taxon_index")
  }
  pos <- numeric(M)
  pos[as.integer(a$event_id) + 1L] <- as.numeric(a$position)
  raw$AEO <- pos
  raw_kind$AEO <- "position_2T"

  ## RASC ranked and scaled
  r <- read_table(file.path(dirs$RASC, "tables", "event_scores.csv"))
  r <- r[order(r$event_id), , drop = FALSE]
  if (!event_encoding_ok(r$event_id, r$event_type, r$taxon_index, T)) {
    stop("RASC event encoding check failed")
  }
  if (!all(taxon_names[as.integer(r$taxon_index) + 1L] == as.character(r$taxon))) {
    stop("RASC taxon names do not match taxon_index")
  }
  eids <- as.integer(r$event_id)
  rasc_cols <- list(RASC_ranked = "ranked_position", RASC_scaled = "scaled_rank_position")
  for (sol in names(rasc_cols)) {
    pos <- numeric(M)
    pos[eids + 1L] <- as.numeric(r[[rasc_cols[[sol]]]])
    if (!all(sort(pos) == 0:(M - 1L))) {
      stop(paste(sol, "must be a permutation"))
    }
    raw[[sol]] <- pos
    raw_kind[[sol]] <- "position_2T"
  }

  solutions <- lapply(ALL_SOLUTIONS, function(sol) {
    list(raw = raw[[sol]], norm = normalize_score(raw[[sol]]), raw_kind = raw_kind[[sol]])
  })
  names(solutions) <- ALL_SOLUTIONS

  list(
    tag = tag,
    T = T,
    M = M,
    taxa = taxa,
    taxon_names = taxon_names,
    observed = observed,
    solutions = solutions,
    dirs = dirs
  )
}


constraint_edges <- function(observed, T) {
  edges <- data.frame(
    u = 2L * (0:(T - 1L)),
    v = 2L * (0:(T - 1L)) + 1L
  )
  for (sid in unique(observed$section_id)) {
    grp <- observed[observed$section_id == sid, , drop = FALSE]
    tx <- as.integer(grp$taxon_index)
    bk <- as.numeric(grp$obs_base_horizon)
    ti <- as.numeric(grp$obs_top_horizon)
    m <- outer(ti, bk, ">")
    diag(m) <- FALSE
    idx <- which(m, arr.ind = TRUE)
    if (nrow(idx) > 0L) {
      i_tax <- tx[idx[, 1L]]
      k_tax <- tx[idx[, 2L]]
      edges <- rbind(edges, data.frame(
        u = 2L * k_tax,
        v = 2L * i_tax + 1L
      ))
    }
  }
  edges <- unique(edges)
  edges <- edges[order(edges$u, edges$v), , drop = FALSE]
  rownames(edges) <- NULL
  edges
}


local_event_sections <- function(observed) {
  out <- list()
  for (sid in unique(observed$section_id)) {
    grp <- observed[observed$section_id == sid, , drop = FALSE]
    tx <- as.integer(grp$taxon_index)
    base <- as.numeric(grp$obs_base_horizon)
    top <- as.numeric(grp$obs_top_horizon)
    out[[length(out) + 1L]] <- list(
      section_id = sid,
      event_ids = as.vector(rbind(2L * tx, 2L * tx + 1L)),
      taxon = as.vector(rbind(tx, tx)),
      levels = as.vector(rbind(base, top))
    )
  }
  out
}


local_pair_stats_one <- function(sc, tx, lv) {
  n <- length(sc)
  conc <- disc <- ltie <- 0L
  if (n >= 2L) {
    pairs <- combn(n, 2L)
    i <- pairs[1L, ]
    j <- pairs[2L, ]
    keep <- tx[i] != tx[j] & lv[i] != lv[j]
    if (any(keep)) {
      i <- i[keep]
      j <- j[keep]
      older_is_i <- lv[i] < lv[j]
      older <- ifelse(older_is_i, i, j)
      younger <- ifelse(older_is_i, j, i)
      so <- sc[older]
      sy <- sc[younger]
      conc <- sum(so < sy)
      disc <- sum(so > sy)
      ltie <- sum(so == sy)
    }
  }
  tau <- NA_real_
  if (n >= 2L && diff(range(lv)) > 0) {
    t <- suppressWarnings(cor(sc, lv, method = "kendall"))
    if (is.finite(t)) tau <- as.numeric(t)
  }
  list(conc = as.integer(conc), disc = as.integer(disc), tie = as.integer(ltie), tau = tau)
}


solution_metrics <- function(scores_norm, edges, sections) {
  a <- scores_norm[edges$u + 1L]
  b <- scores_norm[edges$v + 1L]
  sat <- sum(a < b)
  tie <- sum(a == b)
  vio <- sum(a > b)
  n_edges <- nrow(edges)

  conc <- disc <- ltie <- 0
  taus <- numeric(0)
  for (sec in sections) {
    ps <- local_pair_stats_one(scores_norm[sec$event_ids + 1L], sec$taxon, sec$levels)
    conc <- conc + ps$conc
    disc <- disc + ps$disc
    ltie <- ltie + ps$tie
    if (!is.na(ps$tau)) taus <- c(taus, ps$tau)
  }
  ltotal <- conc + disc + ltie

  vals <- table(round(scores_norm, 12))
  counts <- as.numeric(vals)
  total_pairs <- length(scores_norm) * (length(scores_norm) - 1) / 2
  tied_pairs <- sum(counts * (counts - 1) / 2)

  list(
    n_events = as.integer(length(scores_norm)),
    n_unique_score_levels = as.integer(length(vals)),
    event_tie_pair_fraction = if (total_pairs > 0) tied_pairs / total_pairs else NA_real_,
    constraint_edges = as.integer(n_edges),
    constraint_strict_satisfied = as.integer(sat),
    constraint_tied = as.integer(tie),
    constraint_violated = as.integer(vio),
    constraint_strict_satisfaction_rate = sat / n_edges,
    constraint_tie_rate = tie / n_edges,
    constraint_violation_rate = vio / n_edges,
    local_pairs_total = as.integer(ltotal),
    local_pairs_concordant = as.integer(conc),
    local_pairs_discordant = as.integer(disc),
    local_pairs_tied = as.integer(ltie),
    local_pair_concordance_rate = if (ltotal > 0) conc / ltotal else NA_real_,
    local_pair_discordance_rate = if (ltotal > 0) disc / ltotal else NA_real_,
    local_pair_tie_rate = if (ltotal > 0) ltie / ltotal else NA_real_,
    local_strict_discordance_rate = if ((conc + disc) > 0) disc / (conc + disc) else NA_real_,
    section_tau_mean = if (length(taus)) mean(taus) else NA_real_,
    section_tau_median = if (length(taus)) median(taus) else NA_real_,
    section_tau_min = if (length(taus)) min(taus) else NA_real_,
    n_sections_scored = as.integer(length(taus))
  )
}


pairwise_tau_matrix <- function(solutions) {
  n <- length(ALL_SOLUTIONS)
  mat <- diag(n)
  dimnames(mat) <- list(ALL_SOLUTIONS, ALL_SOLUTIONS)
  for (i in seq_len(n - 1L)) {
    for (j in (i + 1L):n) {
      t <- cor(
        solutions[[ALL_SOLUTIONS[i]]]$norm,
        solutions[[ALL_SOLUTIONS[j]]]$norm,
        method = "kendall"
      )
      mat[i, j] <- mat[j, i] <- as.numeric(t)
    }
  }
  mat
}


consensus_pair_stats <- function(solutions, primary = PRIMARY_SOLUTIONS) {
  mat <- do.call(rbind, lapply(primary, function(s) solutions[[s]]$norm))
  M <- ncol(mat)
  iu <- combn(M, 2L)
  d <- mat[, iu[2L, ], drop = FALSE] - mat[, iu[1L, ], drop = FALSE]
  pos <- colSums(d > 0) > 0
  neg <- colSums(d < 0) > 0
  all_strict <- colSums(d != 0) == nrow(d)
  unanimous <- all_strict & (colSums(d > 0) == nrow(d) | colSums(d < 0) == nrow(d))
  contested <- pos & neg
  partial <- !unanimous & !contested
  total <- ncol(iu)
  list(
    primary_solutions = as.character(primary),
    event_pairs_total = as.integer(total),
    unanimous_strict_pairs = as.integer(sum(unanimous)),
    unanimous_strict_fraction = mean(unanimous),
    contested_pairs = as.integer(sum(contested)),
    contested_fraction = mean(contested),
    partial_or_tied_pairs = as.integer(sum(partial)),
    partial_or_tied_fraction = mean(partial)
  )
}


std0 <- function(x) sqrt(mean((x - mean(x))^2))


row_std0 <- function(mat) {
  sqrt(rowMeans((mat - rowMeans(mat))^2))
}


p95_type7 <- function(x) {
  unname(quantile(x, 0.95, type = 7))
}


build_event_table <- function(data) {
  M <- data$M
  idx <- 0:(M - 1L)
  t <- idx %/% 2L
  event_type <- ifelse(idx %% 2L == 0L, "FAD", "LAD")
  df <- data.frame(
    event_id = idx,
    event_type = event_type,
    taxon_index = t,
    taxon = data$taxon_names[t + 1L],
    event_label = paste0(event_type, "|", data$taxon_names[t + 1L]),
    stringsAsFactors = FALSE
  )
  normmat <- do.call(rbind, lapply(ALL_SOLUTIONS, function(s) data$solutions[[s]]$norm))
  rawmat <- do.call(rbind, lapply(ALL_SOLUTIONS, function(s) data$solutions[[s]]$raw))
  rownames(normmat) <- ALL_SOLUTIONS
  rownames(rawmat) <- ALL_SOLUTIONS

  for (s in ALL_SOLUTIONS) {
    df[[paste0("raw_", s)]] <- as.numeric(rawmat[s, ])
    df[[paste0("norm_", s)]] <- as.numeric(normmat[s, ])
  }
  prim <- normmat[PRIMARY_SOLUTIONS, , drop = FALSE]
  all6 <- normmat
  df$primary_mean_norm <- colMeans(prim)
  df$primary_std_norm <- apply(prim, 2L, std0)
  df$primary_min_norm <- apply(prim, 2L, min)
  df$primary_max_norm <- apply(prim, 2L, max)
  df$primary_range_norm <- df$primary_max_norm - df$primary_min_norm
  df$all6_mean_norm <- colMeans(all6)
  df$all6_std_norm <- apply(all6, 2L, std0)
  df$all6_range_norm <- apply(all6, 2L, max) - apply(all6, 2L, min)
  rownames(df) <- NULL
  df
}


build_taxon_table <- function(data) {
  T <- data$T
  idx <- 0:(T - 1L)
  df <- data.frame(
    taxon_index = idx,
    taxon = data$taxon_names,
    stringsAsFactors = FALSE
  )
  for (s in ALL_SOLUTIONS) {
    f <- data$solutions[[s]]$norm[2L * idx + 1L]
    l <- data$solutions[[s]]$norm[2L * idx + 2L]
    df[[paste0("FAD_norm_", s)]] <- f
    df[[paste0("LAD_norm_", s)]] <- l
    df[[paste0("mid_norm_", s)]] <- (f + l) / 2
  }
  fadmat <- do.call(cbind, lapply(PRIMARY_SOLUTIONS, function(s) {
    data$solutions[[s]]$norm[2L * idx + 1L]
  }))
  ladmat <- do.call(cbind, lapply(PRIMARY_SOLUTIONS, function(s) {
    data$solutions[[s]]$norm[2L * idx + 2L]
  }))
  midmat <- (fadmat + ladmat) / 2
  df$FAD_primary_mean <- rowMeans(fadmat)
  df$FAD_primary_std <- row_std0(fadmat)
  df$LAD_primary_mean <- rowMeans(ladmat)
  df$LAD_primary_std <- row_std0(ladmat)
  df$mid_primary_mean <- rowMeans(midmat)
  df$mid_primary_std <- row_std0(midmat)
  df$range_primary_mean <- rowMeans(ladmat - fadmat)
  rownames(df) <- NULL
  df
}


build_section_consistency <- function(data, sections) {
  rows <- list()
  for (sol in ALL_SOLUTIONS) {
    for (sec in sections) {
      sc <- data$solutions[[sol]]$norm[sec$event_ids + 1L]
      ps <- local_pair_stats_one(sc, sec$taxon, sec$levels)
      total <- ps$conc + ps$disc + ps$tie
      strict <- ps$conc + ps$disc
      rows[[length(rows) + 1L]] <- data.frame(
        solution = sol,
        label = SOLUTION_LABELS[[sol]],
        section_id = sec$section_id,
        n_local_ranges = as.integer(length(sec$event_ids) / 2L),
        n_local_events = as.integer(length(sec$event_ids)),
        local_pairs_total = as.integer(total),
        local_pairs_concordant = ps$conc,
        local_pairs_discordant = ps$disc,
        local_pairs_tied = ps$tie,
        local_pair_concordance_rate = if (total > 0) ps$conc / total else NA_real_,
        local_pair_discordance_rate = if (total > 0) ps$disc / total else NA_real_,
        local_pair_tie_rate = if (total > 0) ps$tie / total else NA_real_,
        local_strict_discordance_rate = if (strict > 0) ps$disc / strict else NA_real_,
        section_tau_b = ps$tau,
        stringsAsFactors = FALSE
      )
    }
  }
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


build_event_type_summary <- function(event_df) {
  rows <- lapply(c("FAD", "LAD"), function(et) {
    sub <- event_df[event_df$event_type == et, , drop = FALSE]
    data.frame(
      event_type = et,
      n_events = as.integer(nrow(sub)),
      primary_std_norm_mean = mean(sub$primary_std_norm),
      primary_std_norm_median = median(sub$primary_std_norm),
      primary_std_norm_p95 = p95_type7(sub$primary_std_norm),
      primary_std_norm_max = max(sub$primary_std_norm),
      primary_range_norm_mean = mean(sub$primary_range_norm),
      primary_range_norm_median = median(sub$primary_range_norm),
      frac_primary_std_gt_0.1 = mean(sub$primary_std_norm > 0.1),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


build_method_extremeness <- function(event_df) {
  tol <- 1e-12
  normmat <- do.call(cbind, lapply(PRIMARY_SOLUTIONS, function(s) {
    event_df[[paste0("norm_", s)]]
  }))
  colnames(normmat) <- PRIMARY_SOLUTIONS
  minv <- event_df$primary_min_norm
  maxv <- event_df$primary_max_norm
  meanv <- event_df$primary_mean_norm
  rows <- lapply(seq_along(PRIMARY_SOLUTIONS), function(j) {
    sol <- PRIMARY_SOLUTIONS[j]
    v <- normmat[, j]
    other <- normmat[, -j, drop = FALSE]
    at_min <- v <= minv + tol
    at_max <- v >= maxv - tol
    extreme_any <- at_min | at_max
    unique_min <- v < apply(other, 1L, min) - tol
    unique_max <- v > apply(other, 1L, max) + tol
    extreme_unique <- unique_min | unique_max
    dev <- abs(v - meanv)
    data.frame(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      n_events = as.integer(length(v)),
      mean_abs_dev_from_primary_mean = mean(dev),
      median_abs_dev_from_primary_mean = median(dev),
      p95_abs_dev_from_primary_mean = p95_type7(dev),
      max_abs_dev_from_primary_mean = max(dev),
      extreme_any_count = as.integer(sum(extreme_any)),
      extreme_any_rate = mean(extreme_any),
      extreme_unique_count = as.integer(sum(extreme_unique)),
      extreme_unique_rate = mean(extreme_unique),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


build_stability_table <- function(event5, event10) {
  m <- match(event5$event_label, event10$event_label)
  if (anyNA(m)) stop("S5 event labels are not a subset of S10")
  rows <- lapply(ALL_SOLUTIONS, function(sol) {
    n5 <- event5[[paste0("norm_", sol)]]
    n10 <- event10[[paste0("norm_", sol)]][m]
    d <- n10 - n5
    ad <- abs(d)
    data.frame(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      n_common_events = as.integer(length(n5)),
      kendall_tau_b = as.numeric(cor(n5, n10, method = "kendall")),
      mean_abs_norm_shift = mean(ad),
      median_abs_norm_shift = median(ad),
      p95_abs_norm_shift = p95_type7(ad),
      max_abs_norm_shift = max(ad),
      frac_abs_shift_gt_0.05 = mean(ad > 0.05),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


RESOLUTION_SPAN_WIDTH <- 0.1
RESOLUTION_WINDOW_STEP <- 0.01


window_levels_summary <- function(levels, width = RESOLUTION_SPAN_WIDTH, step = RESOLUTION_WINDOW_STEP) {
  starts <- round(seq(0, 1 - width, by = step), 10)
  counts <- vapply(starts, function(a) {
    b <- a + width
    if (b >= 1 - 1e-12) {
      sum(levels >= a - 1e-12 & levels <= b + 1e-12)
    } else {
      sum(levels >= a - 1e-12 & levels < b - 1e-12)
    }
  }, integer(1))
  c(median = unname(stats::median(counts)), min = min(counts), max = max(counts))
}


resolution_stats_one <- function(scores_norm) {
  levels <- sort(unique(round(scores_norm, 12)))
  u <- length(levels)
  gaps <- if (u >= 2L) diff(levels) else NA_real_
  win <- window_levels_summary(levels)
  list(
    n_events = length(scores_norm),
    n_unique_levels = u,
    occupied_span_norm = levels[u] - levels[1L],
    levels_per_unit_span = u,
    levels_per_0.1_span = RESOLUTION_SPAN_WIDTH * u,
    median_gap_norm = if (u >= 2L) stats::median(gaps) else NA_real_,
    max_gap_norm = if (u >= 2L) max(gaps) else NA_real_,
    window_0.1_median_levels = win[["median"]],
    window_0.1_min_levels = as.integer(win[["min"]]),
    window_0.1_max_levels = as.integer(win[["max"]])
  )
}


build_resolution_summary <- function(res5, res10) {
  rows <- lapply(ALL_SOLUTIONS, function(sol) {
    s5 <- resolution_stats_one(res5$data$solutions[[sol]]$norm)
    s10 <- resolution_stats_one(res10$data$solutions[[sol]]$norm)
    data.frame(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      n_events_5sections = as.integer(s5$n_events),
      n_unique_levels_5sections = as.integer(s5$n_unique_levels),
      occupied_span_norm_5sections = s5$occupied_span_norm,
      levels_per_unit_span_5sections = s5$levels_per_unit_span,
      levels_per_0.1_span_5sections = s5$levels_per_0.1_span,
      median_gap_norm_5sections = s5$median_gap_norm,
      max_gap_norm_5sections = s5$max_gap_norm,
      window_0.1_median_levels_5sections = s5$window_0.1_median_levels,
      window_0.1_min_levels_5sections = s5$window_0.1_min_levels,
      window_0.1_max_levels_5sections = s5$window_0.1_max_levels,
      n_events_10sections = as.integer(s10$n_events),
      n_unique_levels_10sections = as.integer(s10$n_unique_levels),
      occupied_span_norm_10sections = s10$occupied_span_norm,
      levels_per_unit_span_10sections = s10$levels_per_unit_span,
      levels_per_0.1_span_10sections = s10$levels_per_0.1_span,
      median_gap_norm_10sections = s10$median_gap_norm,
      max_gap_norm_10sections = s10$max_gap_norm,
      window_0.1_median_levels_10sections = s10$window_0.1_median_levels,
      window_0.1_min_levels_10sections = s10$window_0.1_min_levels,
      window_0.1_max_levels_10sections = s10$window_0.1_max_levels,
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


read_runtime_field <- function(res, method) {
  s <- read_json_relaxed(file.path(res$data$dirs[[method]], "summary.json"))
  if (!is.null(s$runtime_sec)) {
    return(list(value = as.numeric(s$runtime_sec), field = "runtime_sec"))
  }
  if (!is.null(s$runtime_total_s)) {
    return(list(value = as.numeric(s$runtime_total_s), field = "runtime_total_s"))
  }
  stop(paste("No runtime field in summary.json for", method))
}


build_runtime_summary <- function(res5, res10) {
  rows <- lapply(METHODS, function(method) {
    r5 <- read_runtime_field(res5, method)
    r10 <- read_runtime_field(res10, method)
    if (r5$field != r10$field) stop("Runtime field mismatch between runs for ", method)
    rt5 <- r5$value
    rt10 <- r10$value
    ne5 <- as.integer(res5$summary$n_events)
    ne10 <- as.integer(res10$summary$n_events)
    data.frame(
      method = method,
      label = method,
      runtime_field = r5$field,
      n_sections_5sections = as.integer(res5$summary$n_sections),
      n_sections_10sections = as.integer(res10$summary$n_sections),
      n_events_5sections = ne5,
      n_events_10sections = ne10,
      runtime_5sections_s = rt5,
      runtime_10sections_s = rt10,
      runtime_per_event_ms_5sections = 1000 * rt5 / ne5,
      runtime_per_event_ms_10sections = 1000 * rt10 / ne10,
      events_per_second_5sections = ne5 / rt5,
      events_per_second_10sections = ne10 / rt10,
      runtime_ratio_10_over_5 = rt10 / rt5,
      per_event_ms_ratio_10_over_5 = (rt10 / ne10) / (rt5 / ne5),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


compare_run <- function(root, tag, dirs = NULL, run_name = NULL) {
  data <- load_method_scores(root, tag, dirs = dirs)
  T <- data$T
  M <- data$M
  edges <- constraint_edges(data$observed, T)
  sections <- local_event_sections(data$observed)

  conop_summary <- read_json_relaxed(file.path(data$dirs$CONOP, "summary.json"))
  expected_edges <- as.integer(conop_summary$instance$n_order_constraint_edges)
  if (nrow(edges) != expected_edges) {
    stop(sprintf("constraint edge mismatch: %d vs CONOP %d", nrow(edges), expected_edges))
  }
  expected_ranges <- as.integer(conop_summary$instance$n_local_ranges)
  if (nrow(data$observed) != expected_ranges) {
    stop("local range count mismatch with CONOP instance")
  }

  metric_rows <- lapply(ALL_SOLUTIONS, function(sol) {
    rec <- list(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      score_description = SCORE_DESCRIPTIONS[[sol]]
    )
    m <- solution_metrics(data$solutions[[sol]]$norm, edges, sections)
    as.data.frame(c(rec, m), stringsAsFactors = FALSE, check.names = FALSE)
  })
  metrics_df <- do.call(rbind, metric_rows)
  rownames(metrics_df) <- NULL

  tau_mat <- pairwise_tau_matrix(data$solutions)
  tau_df <- data.frame(
    solution = ALL_SOLUTIONS,
    as.data.frame(tau_mat, check.names = FALSE),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  rownames(tau_df) <- NULL

  consensus <- consensus_pair_stats(data$solutions)
  event_df <- build_event_table(data)
  taxon_df <- build_taxon_table(data)
  top_dis <- event_df[order(-event_df$primary_std_norm, -event_df$primary_range_norm), , drop = FALSE]
  top_dis <- top_dis[1:min(15L, nrow(top_dis)), , drop = FALSE]
  rownames(top_dis) <- NULL

  conop_row <- metrics_df[metrics_df$solution == "CONOP", , drop = FALSE]
  conop_diag_rate <- as.numeric(conop_summary$diagnostics$ordinal_inversion_rate_vs_best_sequence)
  if (abs(conop_row$local_strict_discordance_rate - conop_diag_rate) > 1e-12) {
    stop("CONOP local discordance does not match CONOP diagnostics")
  }

  section_df <- build_section_consistency(data, sections)
  event_type_df <- build_event_type_summary(event_df)
  extremeness_df <- build_method_extremeness(event_df)

  tau_json <- setNames(
    lapply(seq_len(nrow(tau_mat)), function(i) {
      setNames(as.list(as.numeric(tau_mat[i, ])), colnames(tau_mat))
    }),
    rownames(tau_mat)
  )

  summary <- list(
    run_name = if (is.null(run_name)) paste0("comparison_example_", tag) else run_name,
    sections_tag = tag,
    n_sections = as.integer(length(sections)),
    n_taxa = as.integer(T),
    n_events = as.integer(M),
    n_observed_local_ranges = as.integer(nrow(data$observed)),
    n_constraint_edges = as.integer(nrow(edges)),
    solutions = ALL_SOLUTIONS,
    primary_solutions = PRIMARY_SOLUTIONS,
    solution_labels = SOLUTION_LABELS,
    score_descriptions = SCORE_DESCRIPTIONS,
    consensus = consensus,
    metrics = metrics_df,
    pairwise_kendall_tau_b = tau_json,
    top_disagreement_events = top_dis[, c(
      "event_id", "event_label", "primary_std_norm", "primary_range_norm",
      "primary_mean_norm"
    )],
    event_type_summary = event_type_df,
    method_extremeness = extremeness_df,
    files = list(
      tables = c(
        "method_metrics.csv", "pairwise_kendall_tau.csv",
        "event_scores_all_methods.csv", "taxon_scores_all_methods.csv",
        "top_disagreement_events.csv", "section_consistency.csv",
        "event_type_summary.csv", "method_extremeness.csv"
      ),
      figures = c(
        "pairwise_kendall_tau.png", "stratigraphic_consistency.png",
        "event_rank_spread.png", "section_consistency_heatmap.png",
        "disagreement_structure.png"
      )
    )
  )

  list(
    summary = summary,
    metrics_df = metrics_df,
    tau_df = tau_df,
    tau_mat = tau_mat,
    event_df = event_df,
    taxon_df = taxon_df,
    top_disagreement_df = top_dis,
    section_df = section_df,
    event_type_df = event_type_df,
    extremeness_df = extremeness_df,
    data = data,
    edges = edges,
    sections = sections
  )
}
