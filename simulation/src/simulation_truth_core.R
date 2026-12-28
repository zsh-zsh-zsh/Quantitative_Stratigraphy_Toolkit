## Simulation truth and sampling analysis core (R).

TRUTH_SOLUTION_ORDER <- c(PRIMARY_SOLUTIONS, "RASC_scaled", "OBSERVED_RAW")
TRUTH_SOLUTION_LABELS <- c(
  SOLUTION_LABELS,
  RASC_scaled = "RASC (scaled)",
  OBSERVED_RAW = "Observed pooled range"
)


read_simulation_inputs <- function(simulation_dir) {
  data_dir <- file.path(simulation_dir, "data")
  raw <- read.csv(
    file.path(data_dir, "sim5_sections_raw.csv"),
    stringsAsFactors = FALSE, check.names = FALSE, fileEncoding = "GB18030"
  )
  truth <- read.csv(file.path(data_dir, "simulation_species_truth.csv"), stringsAsFactors = FALSE)
  sections <- read.csv(file.path(data_dir, "simulation_sections.csv"), stringsAsFactors = FALSE)
  design <- read_json_relaxed(file.path(data_dir, "simulation_design.json"))
  list(raw = raw, truth = truth, sections = sections, design = design)
}


quantile_summary <- function(x) {
  x <- x[is.finite(x)]
  c(
    n = length(x),
    mean = mean(x),
    median = median(x),
    p95 = p95_type7(x),
    max = max(x)
  )
}


build_sampling_tables <- function(raw, truth, sections) {
  raw$section_id <- as.character(raw$section_id)
  raw$identified_name <- as.character(raw$identified_name)
  occ_key <- paste(raw$section_id, raw$identified_name, sep = "\r")
  occ_split <- split(raw, occ_key)

  local_rows <- list()
  for (si in seq_len(nrow(sections))) {
    sec <- sections[si, , drop = FALSE]
    sid <- as.character(sec$section_id)
    n_h <- as.integer(sec$n_horizons)
    j <- 0:(n_h - 1L)
    h_time <- sec$start_time + (j + 0.5) * sec$horizon_step
    for (ti in seq_len(nrow(truth))) {
      tr <- truth[ti, , drop = FALSE]
      potential_idx <- which(h_time >= tr$true_FAD_time & h_time <= tr$true_LAD_time)
      if (length(potential_idx) == 0L) next
      potential <- potential_idx - 1L
      key <- paste(sid, tr$taxon, sep = "\r")
      ob <- occ_split[[key]]
      sampled_j <- if (is.null(ob)) integer(0) else
        sort(unique(as.integer(round(ob$depth_from))))
      if (!all(sampled_j %in% potential)) {
        stop(sprintf("sampled horizon outside true range for %s / %s", sid, tr$taxon))
      }
      n_pot <- length(potential)
      n_samp <- length(sampled_j)
      detected <- n_samp > 0L
      true_local_base <- max(tr$true_FAD_time, sec$start_time)
      true_local_top <- min(tr$true_LAD_time, sec$end_time)
      pot_base <- h_time[potential_idx[1L]]
      pot_top <- h_time[potential_idx[n_pot]]
      obs_base <- if (detected) h_time[sampled_j[1L] + 1L] else NA_real_
      obs_top <- if (detected) h_time[sampled_j[n_samp] + 1L] else NA_real_
      intervals_in_obs <- if (detected) {
        sum(j >= sampled_j[1L] & j <= sampled_j[n_samp] & j %in% potential)
      } else 0L
      row_vals <- list(
        section_id = sid,
        taxon_index = as.integer(tr$taxon_index),
        taxon = as.character(tr$taxon),
        true_FAD_time = tr$true_FAD_time,
        true_LAD_time = tr$true_LAD_time,
        detectability = tr$detectability,
        section_start = sec$start_time,
        section_end = sec$end_time,
        n_horizons = n_h,
        horizon_step = sec$horizon_step,
        potential_horizons = n_pot,
        sampled_horizons = n_samp,
        empirical_detection_rate = n_samp / n_pot,
        detected = detected,
        first_potential_h = potential[1L],
        last_potential_h = potential[n_pot],
        obs_first_h = if (detected) sampled_j[1L] else NA_integer_,
        obs_last_h = if (detected) sampled_j[n_samp] else NA_integer_,
        true_local_base = true_local_base,
        true_local_top = true_local_top,
        potential_local_base = pot_base,
        potential_local_top = pot_top,
        obs_local_base = obs_base,
        obs_local_top = obs_top,
        base_delay_true = if (detected) obs_base - true_local_base else NA_real_,
        top_advance_true = if (detected) true_local_top - obs_top else NA_real_,
        base_delay_potential = if (detected) obs_base - pot_base else NA_real_,
        top_advance_potential = if (detected) pot_top - obs_top else NA_real_,
        local_duration_obs = if (detected) obs_top - obs_base else NA_real_,
        local_duration_true = true_local_top - true_local_base,
        local_duration_potential = pot_top - pot_base,
        local_coverage_vs_true = if (detected) (obs_top - obs_base) / (true_local_top - true_local_base) else NA_real_,
        local_coverage_vs_potential = if (detected && pot_top > pot_base) (obs_top - obs_base) / (pot_top - pot_base) else
          if (detected) 1 else NA_real_,
        interior_gap_horizons = if (detected) intervals_in_obs - n_samp else NA_integer_
      )
      bad <- lengths(row_vals) != 1L
      if (any(bad)) {
        stop(sprintf("Non-scalar sampling field(s) for %s / %s: %s",
                     sid, tr$taxon, paste(names(row_vals)[bad], collapse = ", ")))
      }
      local_rows[[length(local_rows) + 1L]] <- as.data.frame(row_vals, stringsAsFactors = FALSE)
    }
  }
  local <- do.call(rbind, local_rows)
  rownames(local) <- NULL

  section_rows <- lapply(seq_len(nrow(sections)), function(si) {
    sec <- sections[si, , drop = FALSE]
    sid <- as.character(sec$section_id)
    sub <- local[local$section_id == sid, , drop = FALSE]
    det <- sub[sub$detected, , drop = FALSE]
    data.frame(
      section_id = sid,
      start_time = sec$start_time,
      end_time = sec$end_time,
      n_horizons = as.integer(sec$n_horizons),
      base_detection = sec$base_detection,
      n_potential_pairs = as.integer(nrow(sub)),
      n_detected_pairs = as.integer(nrow(det)),
      n_missed_pairs = as.integer(sum(!sub$detected)),
      pair_detection_fraction = nrow(det) / nrow(sub),
      potential_occurrences = as.integer(sum(sub$potential_horizons)),
      sampled_occurrences = as.integer(sum(sub$sampled_horizons)),
      empirical_detection_rate = sum(sub$sampled_horizons) / sum(sub$potential_horizons),
      mean_base_delay_true = mean(det$base_delay_true),
      median_base_delay_true = median(det$base_delay_true),
      mean_top_advance_true = mean(det$top_advance_true),
      median_top_advance_true = median(det$top_advance_true),
      mean_base_delay_potential = mean(det$base_delay_potential),
      median_base_delay_potential = median(det$base_delay_potential),
      mean_top_advance_potential = mean(det$top_advance_potential),
      median_top_advance_potential = median(det$top_advance_potential),
      mean_local_coverage_vs_true = mean(det$local_coverage_vs_true),
      median_local_coverage_vs_potential = median(det$local_coverage_vs_potential),
      total_interior_gap_horizons = as.integer(sum(det$interior_gap_horizons)),
      stringsAsFactors = FALSE
    )
  })
  section_summary <- do.call(rbind, section_rows)
  rownames(section_summary) <- NULL

  global_rows <- lapply(seq_len(nrow(truth)), function(ti) {
    tr <- truth[ti, , drop = FALSE]
    sub <- local[local$taxon_index == tr$taxon_index, , drop = FALSE]
    det <- sub[sub$detected, , drop = FALSE]
    if (nrow(det) == 0L) stop("Species without observed occurrences: ", tr$taxon)
    obs_base <- min(det$obs_local_base)
    obs_top <- max(det$obs_local_top)
    data.frame(
      taxon_index = as.integer(tr$taxon_index),
      taxon = as.character(tr$taxon),
      taxon_group = as.character(tr$taxon_group),
      detectability = tr$detectability,
      true_FAD_time = tr$true_FAD_time,
      true_LAD_time = tr$true_LAD_time,
      true_duration = tr$true_LAD_time - tr$true_FAD_time,
      n_potential_sections = as.integer(nrow(sub)),
      n_detected_sections = as.integer(nrow(det)),
      sections_missed = as.integer(nrow(sub) - nrow(det)),
      n_potential_horizons = as.integer(sum(sub$potential_horizons)),
      n_sampled_horizons = as.integer(sum(sub$sampled_horizons)),
      empirical_detection_rate = sum(sub$sampled_horizons) / sum(sub$potential_horizons),
      observed_global_base = obs_base,
      observed_global_top = obs_top,
      observed_duration = obs_top - obs_base,
      base_delay = obs_base - tr$true_FAD_time,
      top_advance = tr$true_LAD_time - obs_top,
      duration_coverage = (obs_top - obs_base) / (tr$true_LAD_time - tr$true_FAD_time),
      base_delay_fraction = (obs_base - tr$true_FAD_time) / (tr$true_LAD_time - tr$true_FAD_time),
      top_advance_fraction = (tr$true_LAD_time - obs_top) / (tr$true_LAD_time - tr$true_FAD_time),
      stringsAsFactors = FALSE
    )
  })
  global <- do.call(rbind, global_rows)
  rownames(global) <- NULL

  list(local = local, section_summary = section_summary, global = global)
}


build_truth_analysis <- function(comparison_data, truth, sampling_global) {
  Tn <- comparison_data$T
  M <- comparison_data$M
  truth_m <- truth[match(comparison_data$taxon_names, truth$taxon), , drop = FALSE]
  if (anyNA(truth_m$taxon)) stop("Truth taxon set does not match method taxa")
  global_m <- sampling_global[match(comparison_data$taxon_names, sampling_global$taxon), , drop = FALSE]
  if (anyNA(global_m$taxon)) stop("Sampling global table does not match method taxa")

  true_time <- numeric(M)
  true_time[seq(1L, M, by = 2L)] <- truth_m$true_FAD_time
  true_time[seq(2L, M, by = 2L)] <- truth_m$true_LAD_time
  true_norm <- normalize_score(true_time)

  obs_time <- numeric(M)
  obs_time[seq(1L, M, by = 2L)] <- global_m$observed_global_base
  obs_time[seq(2L, M, by = 2L)] <- global_m$observed_global_top
  obs_norm <- normalize_score(obs_time)

  sol_raw <- list()
  sol_norm <- list()
  for (s in ALL_SOLUTIONS) {
    sol_raw[[s]] <- comparison_data$solutions[[s]]$raw
    sol_norm[[s]] <- comparison_data$solutions[[s]]$norm
  }
  sol_raw$OBSERVED_RAW <- obs_time
  sol_norm$OBSERVED_RAW <- obs_norm

  t_idx <- rep(0:(Tn - 1L), each = 2L)
  event_type <- rep(c("FAD", "LAD"), times = Tn)
  event_df <- data.frame(
    event_id = 0:(M - 1L),
    event_type = event_type,
    taxon_index = t_idx,
    taxon = comparison_data$taxon_names[t_idx + 1L],
    event_label = paste0(event_type, "|", comparison_data$taxon_names[t_idx + 1L]),
    true_time = true_time,
    true_norm = true_norm,
    stringsAsFactors = FALSE
  )
  for (s in TRUTH_SOLUTION_ORDER) {
    event_df[[paste0("raw_", s)]] <- sol_raw[[s]]
    event_df[[paste0("norm_", s)]] <- sol_norm[[s]]
    event_df[[paste0("signed_err_", s)]] <- sol_norm[[s]] - true_norm
    event_df[[paste0("abs_err_", s)]] <- abs(sol_norm[[s]] - true_norm)
  }

  iu <- combn(M, 2L)
  true_sign <- sign(true_norm[iu[2L, ]] - true_norm[iu[1L, ]])
  if (any(true_sign == 0)) stop("Truth event times contain ties")

  pair_stats_one <- function(norm_vec) {
    d <- sign(norm_vec[iu[2L, ]] - norm_vec[iu[1L, ]])
    c(
      correct = sum(d == true_sign & d != 0),
      wrong = sum(d == -true_sign & d != 0),
      tied = sum(d == 0)
    )
  }

  fad_ids <- seq(1L, M, by = 2L)
  lad_ids <- seq(2L, M, by = 2L)

  taxon_rows <- list()
  summary_rows <- list()
  for (s in TRUTH_SOLUTION_ORDER) {
    norm_vec <- sol_norm[[s]]
    lab <- TRUTH_SOLUTION_LABELS[[s]]
    ps <- pair_stats_one(norm_vec)
    n_pairs <- sum(ps)
    err_all <- norm_vec - true_norm
    err_fad <- norm_vec[fad_ids] - true_norm[fad_ids]
    err_lad <- norm_vec[lad_ids] - true_norm[lad_ids]

    for (t in 0:(Tn - 1L)) {
      ef <- norm_vec[2L * t + 1L]
      el <- norm_vec[2L * t + 2L]
      tf <- true_norm[2L * t + 1L]
      tl <- true_norm[2L * t + 2L]
      of <- obs_norm[2L * t + 1L]
      ol <- obs_norm[2L * t + 2L]
      fad_err <- ef - tf
      lad_err <- el - tl
      true_width <- tl - tf
      est_width <- el - ef
      range_iou <- max(0, min(el, tl) - max(ef, tf)) /
        (max(el, tl) - min(ef, tf))
      taxon_rows[[length(taxon_rows) + 1L]] <- data.frame(
        solution = s,
        label = lab,
        taxon_index = t,
        taxon = comparison_data$taxon_names[t + 1L],
        true_FAD_norm = tf,
        true_LAD_norm = tl,
        observed_FAD_norm = of,
        observed_LAD_norm = ol,
        est_FAD_norm = ef,
        est_LAD_norm = el,
        fad_signed_err = fad_err,
        lad_signed_err = lad_err,
        fad_abs_err = abs(fad_err),
        lad_abs_err = abs(lad_err),
        boundary_abs_err_mean = (abs(fad_err) + abs(lad_err)) / 2,
        true_width_norm = true_width,
        est_width_norm = est_width,
        width_err = est_width - true_width,
        width_abs_err = abs(est_width - true_width),
        width_underestimated = est_width < true_width - 1e-12,
        range_iou = range_iou,
        fad_extension_vs_observed = of - ef,
        lad_extension_vs_observed = el - ol,
        fad_abs_err_reduction_vs_observed = abs(of - tf) - abs(fad_err),
        lad_abs_err_reduction_vs_observed = abs(ol - tl) - abs(lad_err),
        stringsAsFactors = FALSE
      )
    }
    taxon_sub <- do.call(rbind, taxon_rows[(length(taxon_rows) - Tn + 1L):length(taxon_rows)])
    rownames(taxon_sub) <- NULL

    summary_rows[[length(summary_rows) + 1L]] <- data.frame(
      solution = s,
      label = lab,
      n_taxa = as.integer(Tn),
      n_events = as.integer(M),
      kendall_tau_b_truth = as.numeric(cor(norm_vec, true_norm, method = "kendall")),
      kendall_tau_b_fad_truth = as.numeric(cor(norm_vec[fad_ids], true_norm[fad_ids], method = "kendall")),
      kendall_tau_b_lad_truth = as.numeric(cor(norm_vec[lad_ids], true_norm[lad_ids], method = "kendall")),
      event_pairs_total = as.integer(n_pairs),
      event_pairs_correct = as.integer(ps[["correct"]]),
      event_pairs_wrong = as.integer(ps[["wrong"]]),
      event_pairs_tied = as.integer(ps[["tied"]]),
      pairwise_correct_rate = ps[["correct"]] / n_pairs,
      pairwise_wrong_rate = ps[["wrong"]] / n_pairs,
      pairwise_tie_rate = ps[["tied"]] / n_pairs,
      pairwise_strict_accuracy = ps[["correct"]] / (ps[["correct"]] + ps[["wrong"]]),
      mean_abs_event_err_norm = mean(abs(err_all)),
      median_abs_event_err_norm = median(abs(err_all)),
      p95_abs_event_err_norm = p95_type7(abs(err_all)),
      max_abs_event_err_norm = max(abs(err_all)),
      mean_abs_fad_err_norm = mean(abs(err_fad)),
      mean_abs_lad_err_norm = mean(abs(err_lad)),
      mean_signed_fad_err_norm = mean(err_fad),
      mean_signed_lad_err_norm = mean(err_lad),
      mean_abs_boundary_err_norm = mean(taxon_sub$boundary_abs_err_mean),
      median_abs_boundary_err_norm = median(taxon_sub$boundary_abs_err_mean),
      mean_range_iou = mean(taxon_sub$range_iou),
      median_range_iou = median(taxon_sub$range_iou),
      mean_width_err_norm = mean(taxon_sub$width_err),
      median_width_err_norm = median(taxon_sub$width_err),
      mean_width_abs_err_norm = mean(taxon_sub$width_abs_err),
      frac_width_underestimated = mean(taxon_sub$width_underestimated),
      mean_fad_extension_vs_observed_norm = mean(taxon_sub$fad_extension_vs_observed),
      mean_lad_extension_vs_observed_norm = mean(taxon_sub$lad_extension_vs_observed),
      frac_fad_extended_older = mean(taxon_sub$fad_extension_vs_observed > 1e-12),
      frac_lad_extended_younger = mean(taxon_sub$lad_extension_vs_observed > 1e-12),
      mean_fad_abs_err_reduction_vs_observed = mean(taxon_sub$fad_abs_err_reduction_vs_observed),
      mean_lad_abs_err_reduction_vs_observed = mean(taxon_sub$lad_abs_err_reduction_vs_observed),
      stringsAsFactors = FALSE
    )
  }
  taxon_df <- do.call(rbind, taxon_rows)
  rownames(taxon_df) <- NULL
  summary_df <- do.call(rbind, summary_rows)
  rownames(summary_df) <- NULL

  ## Consensus classes among the five primary vectors vs truth.
  prim_mat <- do.call(rbind, lapply(PRIMARY_SOLUTIONS, function(s) sol_norm[[s]]))
  diff_mat <- prim_mat[, iu[2L, ], drop = FALSE] - prim_mat[, iu[1L, ], drop = FALSE]
  pos <- colSums(diff_mat > 0) > 0
  neg <- colSums(diff_mat < 0) > 0
  all_strict <- colSums(diff_mat != 0) == nrow(diff_mat)
  unanimous <- all_strict & (colSums(diff_mat > 0) == nrow(diff_mat) |
                               colSums(diff_mat < 0) == nrow(diff_mat))
  contested <- pos & neg
  partial <- !unanimous & !contested
  consensus_class <- ifelse(unanimous, "unanimous", ifelse(contested, "contested", "partial_or_tied"))
  consensus_class <- factor(consensus_class, levels = c("unanimous", "contested", "partial_or_tied"))

  correct_mat <- matrix(FALSE, nrow = length(PRIMARY_SOLUTIONS), ncol = ncol(diff_mat),
                        dimnames = list(PRIMARY_SOLUTIONS, NULL))
  tie_mat <- matrix(FALSE, nrow = length(PRIMARY_SOLUTIONS), ncol = ncol(diff_mat),
                    dimnames = list(PRIMARY_SOLUTIONS, NULL))
  for (k in seq_along(PRIMARY_SOLUTIONS)) {
    dk <- sign(diff_mat[k, ])
    correct_mat[k, ] <- (dk == true_sign) & (dk != 0)
    tie_mat[k, ] <- dk == 0
  }
  n_correct <- rowSums(correct_mat)
  n_tie <- rowSums(tie_mat)
  n_wrong <- ncol(correct_mat) - n_correct - n_tie
  pair_n_correct <- colSums(correct_mat)
  pair_n_tie <- colSums(tie_mat)
  pair_n_wrong <- nrow(correct_mat) - pair_n_correct - pair_n_tie
  majority_correct <- pair_n_correct > pair_n_wrong
  majority_wrong <- pair_n_wrong > pair_n_correct
  majority_tie <- pair_n_correct == pair_n_wrong

  consensus_rows <- lapply(levels(consensus_class), function(cn) {
    keep <- consensus_class == cn
    n <- sum(keep)
    data.frame(
      consensus_class = cn,
      n_pairs = as.integer(n),
      fraction_of_pairs = n / length(consensus_class),
      unanimous_sign_correct_rate = if (cn == "unanimous") mean(majority_correct[keep]) else NA_real_,
      majority_vote_correct_rate = mean(majority_correct[keep]),
      majority_vote_wrong_rate = mean(majority_wrong[keep]),
      majority_vote_tie_rate = mean(majority_tie[keep]),
      mean_correct_methods = mean(pair_n_correct[keep]),
      mean_tied_methods = mean(pair_n_tie[keep]),
      mean_wrong_methods = mean(pair_n_wrong[keep]),
      stringsAsFactors = FALSE
    )
  })
  consensus_summary <- do.call(rbind, consensus_rows)
  rownames(consensus_summary) <- NULL

  by_class_rows <- list()
  for (k in seq_along(PRIMARY_SOLUTIONS)) {
    s <- PRIMARY_SOLUTIONS[k]
    for (cn in levels(consensus_class)) {
      keep <- consensus_class == cn
      cc <- sum(correct_mat[k, keep])
      ww <- sum(!correct_mat[k, keep] & !tie_mat[k, keep])
      tt <- sum(tie_mat[k, keep])
      by_class_rows[[length(by_class_rows) + 1L]] <- data.frame(
        solution = s,
        label = SOLUTION_LABELS[[s]],
        consensus_class = cn,
        n_pairs = as.integer(sum(keep)),
        correct = as.integer(cc),
        wrong = as.integer(ww),
        tied = as.integer(tt),
        strict_accuracy = cc / (cc + ww),
        stringsAsFactors = FALSE
      )
    }
    by_class_rows[[length(by_class_rows) + 1L]] <- data.frame(
      solution = s,
      label = SOLUTION_LABELS[[s]],
      consensus_class = "overall",
      n_pairs = as.integer(ncol(correct_mat)),
      correct = as.integer(n_correct[k]),
      wrong = as.integer(n_wrong[k]),
      tied = as.integer(n_tie[k]),
      strict_accuracy = n_correct[k] / (n_correct[k] + n_wrong[k]),
      stringsAsFactors = FALSE
    )
  }
  by_class_df <- do.call(rbind, by_class_rows)
  rownames(by_class_df) <- NULL

  list(
    event_df = event_df,
    taxon_df = taxon_df,
    summary_df = summary_df,
    consensus_summary = consensus_summary,
    pairwise_by_class = by_class_df,
    true_time = true_time,
    true_norm = true_norm,
    obs_norm = obs_norm
  )
}


build_resolution_single <- function(res) {
  rows <- lapply(ALL_SOLUTIONS, function(sol) {
    s <- resolution_stats_one(res$data$solutions[[sol]]$norm)
    data.frame(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      n_events = as.integer(s$n_events),
      n_unique_levels = as.integer(s$n_unique_levels),
      occupied_span_norm = s$occupied_span_norm,
      levels_per_unit_span = s$levels_per_unit_span,
      levels_per_0.1_span = s$levels_per_0.1_span,
      median_gap_norm = s$median_gap_norm,
      max_gap_norm = s$max_gap_norm,
      window_0.1_median_levels = s$window_0.1_median_levels,
      window_0.1_min_levels = as.integer(s$window_0.1_min_levels),
      window_0.1_max_levels = as.integer(s$window_0.1_max_levels),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}


build_runtime_single <- function(res) {
  rows <- lapply(METHODS, function(method) {
    r <- read_runtime_field(res, method)
    s <- read_json_relaxed(file.path(res$data$dirs[[method]], "summary.json"))
    ne <- as.integer(res$summary$n_events)
    data.frame(
      method = method,
      label = method,
      runtime_field = r$field,
      n_sections = as.integer(res$summary$n_sections),
      n_events = ne,
      runtime_s = r$value,
      runtime_per_event_ms = 1000 * r$value / ne,
      events_per_second = ne / r$value,
      recorded_utc = if (is.null(s$generated_utc)) NA_character_ else as.character(s$generated_utc),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}
