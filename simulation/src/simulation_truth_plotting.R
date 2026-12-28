## Simulation truth/sampling figures and single-run resolution/runtime figures (R/ggplot2).

TRUTH_PLOT_SOLUTIONS <- c(PRIMARY_SOLUTIONS, "OBSERVED_RAW")
TRUTH_PLOT_COLORS <- c(METHOD_COLORS, RASC_scaled = QS_ROSE, OBSERVED_RAW = QS_LIMESTONE)
TRUTH_PLOT_LABELS <- c(
  unlist(SOLUTION_LABELS),
  RASC_scaled = "RASC (scaled)",
  OBSERVED_RAW = "Observed pooled range"
)

GENUS_COLORS <- c(
  Virtuotaxus = QS_CYAN,
  Simuloceras = QS_ORANGE,
  Fictilites = QS_PLUM,
  Modelina = QS_ROSE,
  Synthetoceras = QS_GOLD,
  Abstractia = QS_AZURE,
  Constructus = QS_TERRACOTTA,
  Horizonia = QS_DEEP
)

SECTION_COLORS <- c(
  SIM_S1 = QS_DEEP,
  SIM_S2 = QS_AZURE,
  SIM_S3 = QS_CYAN,
  SIM_S4 = QS_CORAL,
  SIM_S5 = QS_PLUM
)


italic_taxon_html <- function(x) {
  paste0("<i>", escape_html(as.character(x)), "</i>")
}


plot_simulation_design <- function(sections, truth, raw, path, design) {
  sec <- sections
  sec$y <- rev(seq_len(nrow(sec)))
  obs_h <- unique(raw[, c("section_id", "depth_from")])
  obs_h <- merge(obs_h, sections[, c("section_id", "start_time", "horizon_step")], by = "section_id")
  obs_h$time <- obs_h$start_time + (obs_h$depth_from + 0.5) * obs_h$horizon_step
  obs_h$y <- sec$y[match(obs_h$section_id, sec$section_id)]

  p_top <- ggplot() +
    geom_rect(
      data = sec,
      aes(xmin = start_time, xmax = end_time, ymin = y - 0.28, ymax = y + 0.28, fill = section_id),
      alpha = 0.88, colour = "white", linewidth = 0.5
    ) +
    geom_segment(
      data = obs_h,
      aes(x = time, xend = time, y = y - 0.25, yend = y + 0.25),
      colour = QS_INK, alpha = 0.38, linewidth = 0.22
    ) +
    geom_text(
      data = sec,
      aes(x = start_time + 0.9, y = y,
          label = sprintf("%s  (%.0f-%.0f; H=%d)", section_id, start_time, end_time, n_horizons)),
      hjust = 0, size = 2.6, colour = "white", fontface = "bold"
    ) +
    scale_fill_manual(values = SECTION_COLORS, guide = "none") +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 10), expand = expansion(mult = c(0, 0))) +
    scale_y_continuous(limits = c(0.45, nrow(sec) + 0.65), breaks = NULL, expand = expansion(mult = c(0, 0))) +
    labs(x = NULL, y = NULL, title = "A  Section windows and sampled local horizons (ticks)") +
    theme_qs() +
    theme(
      axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.title.x = element_blank(),
      axis.text.y = element_blank(), axis.ticks.y = element_blank(),
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25),
      plot.title = element_text(size = 9.5, face = "bold", colour = QS_INK)
    )

  tr <- truth[order(truth$true_FAD_time), , drop = FALSE]
  tr$y <- seq_len(nrow(tr))
  tr$taxon_group <- factor(tr$taxon_group, levels = names(GENUS_COLORS))
  genus_labels <- setNames(italic_taxon_html(names(GENUS_COLORS)), names(GENUS_COLORS))

  p_bot <- ggplot(tr, aes(y = y)) +
    geom_segment(
      aes(x = true_FAD_time, xend = true_LAD_time, y = y, yend = y, colour = taxon_group),
      linewidth = 0.85, lineend = "round"
    ) +
    scale_colour_manual(values = GENUS_COLORS, breaks = names(GENUS_COLORS), labels = genus_labels, name = "Genus") +
    scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 10), expand = expansion(mult = c(0, 0))) +
    scale_y_continuous(limits = c(0.4, nrow(tr) + 0.6), breaks = NULL, expand = expansion(mult = c(0, 0))) +
    labs(
      x = "Global relative time (0 oldest -> 100 youngest; not Ma)",
      y = "56 virtual species\n(ordered by true FAD)",
      title = "B  Preset true global ranges of 56 virtual species"
    ) +
    theme_qs() +
    theme(
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25),
      axis.text.y = element_blank(), axis.ticks.y = element_blank(),
      plot.title = element_text(size = 9.5, face = "bold", colour = QS_INK),
      legend.position = "bottom",
      legend.text = ggtext::element_markdown(size = 6.8, colour = QS_INK),
      legend.key.height = grid::unit(0.25, "cm"),
      legend.key.width = grid::unit(0.3, "cm"),
      legend.margin = margin(0, 0, 0, 0)
    ) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

  p <- patchwork::wrap_plots(p_top, p_bot, ncol = 1, heights = c(1, 1.75)) +
    patchwork::plot_annotation(
      title = "Simulated five-section dataset: section windows, sampled horizons and true species ranges",
      subtitle = sprintf(
        "Seed %d; %d virtual species; %d planned local horizons; random occurrence sampling %d / %d potential horizon-species pairs (%.1f%%)",
        as.integer(design$seed), nrow(truth), sum(sections$n_horizons),
        as.integer(design$n_rows_raw), as.integer(design$n_rows_potential),
        100 * as.integer(design$n_rows_raw) / as.integer(design$n_rows_potential)
      ),
      caption = paste0(
        "Sections are contiguous windows in relative global time; depth is a local unit (1 per horizon) increasing upward.\n",
        "Top: bars = section span, ticks = local horizons with at least one sampled occurrence. ",
        "Bottom: each bar = one species' preset true FAD-LAD range; colours distinguish the eight virtual genera."
      ),
      theme = theme(
        plot.title = element_text(size = 11.5, face = "plain", colour = QS_INK),
        plot.subtitle = element_text(size = 8, colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    )
  save_png(p, path, width = 11.2, height = 6.8)
}


plot_truth_vs_observed_ranges <- function(sampling_global, path, n_show = 18L) {
  df <- sampling_global[order(sampling_global$duration_coverage, sampling_global$taxon), , drop = FALSE]
  df <- head(df, n_show)
  df$y <- rev(seq_len(nrow(df)))
  df <- df[order(df$y), , drop = FALSE]
  df$taxon_html <- italic_taxon_html(df$taxon)

  seg <- rbind(
    data.frame(y = df$y, x = df$true_FAD_time, xend = df$true_LAD_time, type = "True range", stringsAsFactors = FALSE),
    data.frame(y = df$y, x = df$observed_global_base, xend = df$observed_global_top,
               type = "Observed pooled range", stringsAsFactors = FALSE)
  )
  seg$type <- factor(seg$type, levels = c("True range", "Observed pooled range"))

  p <- ggplot() +
    geom_segment(
      data = seg,
      aes(x = x, xend = xend, y = y, yend = y, colour = type, linewidth = type),
      lineend = "round"
    ) +
    scale_colour_manual(
      values = c("True range" = QS_CYAN, "Observed pooled range" = QS_ORANGE),
      name = NULL
    ) +
    scale_linewidth_manual(
      values = c("True range" = 2.4, "Observed pooled range" = 1.5),
      guide = "none"
    ) +
    geom_point(
      data = seg[seg$type == "Observed pooled range", , drop = FALSE],
      aes(x = x, y = y), colour = QS_ORANGE, size = 1.2
    ) +
    geom_point(
      data = seg[seg$type == "Observed pooled range", , drop = FALSE],
      aes(x = xend, y = y), colour = QS_ORANGE, size = 1.2
    ) +
    geom_text(
      data = df,
      aes(x = 101.5, y = y, label = sprintf("%.0f%%", 100 * duration_coverage)),
      hjust = 0, size = 2.6, colour = QS_INK
    ) +
    annotate(
      "text", x = 101.5, y = max(df$y) + 0.85, label = "Coverage",
      hjust = 0, size = 2.5, fontface = "bold", colour = QS_INK
    ) +
    scale_x_continuous(limits = c(0, 114), breaks = seq(0, 100, 10), expand = expansion(mult = c(0, 0))) +
    scale_y_continuous(
      breaks = df$y, labels = df$taxon_html,
      limits = c(0.4, max(df$y) + 1.2), expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = "Global relative time (0 oldest -> 100 youngest)",
      y = NULL,
      title = "Strongest sampling contraction: true vs pooled observed ranges",
      subtitle = sprintf("%d of 56 species with lowest observed/true duration coverage", nrow(df)),
      caption = paste0(
        "Cyan bar = preset true FAD-LAD range; orange bar and dots = pooled observed range ",
        "(earliest/latest sampled horizon midpoint across all five sections).\n",
        "Coverage = observed duration / true duration."
      )
    ) +
    theme_qs() +
    theme(
      axis.text.y = ggtext::element_markdown(size = 7.2, colour = QS_INK),
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25),
      legend.position = "bottom",
      plot.caption = element_text(hjust = 0, size = 7.3, colour = QS_INK, lineheight = 1.15)
    ) +
    guides(colour = guide_legend(nrow = 1))
  save_png(p, path, width = 8.8, height = 6.8)
}


plot_sampling_effect_summary <- function(sampling, path) {
  g <- sampling$global
  loc <- sampling$local
  loc_det <- loc[loc$detected, , drop = FALSE]
  sec <- sampling$section_summary
  sec$section_id <- factor(sec$section_id, levels = as.character(sec$section_id))

  mean_cov <- mean(g$duration_coverage)
  med_cov <- median(g$duration_coverage)
  p1 <- ggplot(g, aes(x = duration_coverage)) +
    geom_histogram(bins = 16, fill = QS_FOAM, colour = QS_AZURE, linewidth = 0.25) +
    geom_vline(xintercept = med_cov, linetype = "dashed", colour = QS_INK, linewidth = 0.4) +
    geom_vline(xintercept = mean_cov, linetype = "dotted", colour = QS_TERRACOTTA, linewidth = 0.5) +
    scale_x_continuous(limits = c(0.6, 1.0), breaks = seq(0.6, 1.0, 0.1)) +
    labs(
      x = "Observed duration / true duration",
      y = "Virtual species",
      title = "A  Species-level global range coverage",
      subtitle = sprintf("mean = %.3f (dotted), median = %.3f (dashed); n = %d", mean_cov, med_cov, nrow(g))
    ) +
    theme_qs() +
    theme(panel.grid.major = element_line(colour = QS_FOAM, linewidth = 0.25))

  long_end <- rbind(
    data.frame(metric = "FAD delay\n(observed base - true FAD)", value = g$base_delay, stringsAsFactors = FALSE),
    data.frame(metric = "LAD advance\n(true LAD - observed top)", value = g$top_advance, stringsAsFactors = FALSE)
  )
  lev_end <- c("FAD delay\n(observed base - true FAD)", "LAD advance\n(true LAD - observed top)")
  long_end$metric <- factor(long_end$metric, levels = lev_end)
  ann_end <- do.call(rbind, lapply(lev_end, function(m) {
    v <- long_end$value[long_end$metric == m]
    data.frame(
      metric = m,
      ymax = max(v),
      lab = sprintf("mean %.2f\nmedian %.2f", mean(v), median(v)),
      stringsAsFactors = FALSE
    )
  }))
  ann_end$metric <- factor(ann_end$metric, levels = lev_end)
  p2 <- ggplot(long_end, aes(x = metric, y = value)) +
    geom_boxplot(aes(fill = metric), width = 0.45, outlier.shape = NA, alpha = 0.65,
                 colour = QS_INK, linewidth = 0.35, show.legend = FALSE) +
    geom_jitter(width = 0.11, height = 0, size = 0.8, alpha = 0.45, colour = QS_INK) +
    stat_summary(fun = mean, geom = "point", shape = 23, fill = "white", colour = QS_INK, size = 1.8) +
    geom_text(
      data = ann_end, aes(x = metric, y = ymax, label = lab),
      inherit.aes = FALSE, vjust = -0.25, size = 2.45, colour = QS_INK, lineheight = 0.95
    ) +
    scale_fill_manual(values = c(QS_AZURE, QS_ORANGE)) +
    scale_y_continuous(limits = c(0, max(long_end$value) * 1.25), expand = expansion(mult = c(0, 0))) +
    labs(
      x = NULL, y = "Time units (global relative scale)",
      title = "B  Truncation of pooled observed endpoints",
      subtitle = "Each point = one virtual species; white diamond = mean"
    ) +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.25))

  overall_rate <- sum(sec$sampled_occurrences) / sum(sec$potential_occurrences)
  p3 <- ggplot(sec, aes(x = section_id, y = empirical_detection_rate)) +
    geom_col(aes(fill = section_id), width = 0.62, show.legend = FALSE) +
    geom_text(
      aes(y = empirical_detection_rate - 0.03,
          label = sprintf("%.1f%%\n%d/%d", 100 * empirical_detection_rate,
                          sampled_occurrences, potential_occurrences)),
      vjust = 1, size = 2.35, lineheight = 0.9, colour = "white", fontface = "bold"
    ) +
    geom_hline(yintercept = overall_rate, linetype = "dashed", colour = QS_INK, linewidth = 0.35) +
    scale_fill_manual(values = SECTION_COLORS) +
    scale_y_continuous(limits = c(0, 1.25), breaks = seq(0, 1, 0.25),
                       labels = scales::percent, expand = expansion(mult = c(0, 0))) +
    labs(
      x = NULL, y = "Sampled / potential occurrences",
      title = "C  Empirical detection rate by section",
      subtitle = sprintf("labels: rate (sampled / potential horizons); dashed line = overall %.1f%%", 100 * overall_rate)
    ) +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.25))

  mean_lc <- mean(loc_det$local_coverage_vs_potential)
  med_lc <- median(loc_det$local_coverage_vs_potential)
  frac_one <- mean(loc_det$local_coverage_vs_potential == 1)
  p4 <- ggplot(loc_det, aes(x = local_coverage_vs_potential)) +
    geom_histogram(binwidth = 0.05, boundary = 0, fill = QS_GOLD, colour = QS_ORANGE, linewidth = 0.25) +
    geom_vline(xintercept = med_lc, linetype = "dashed", colour = QS_INK, linewidth = 0.4) +
    geom_vline(xintercept = mean_lc, linetype = "dotted", colour = QS_TERRACOTTA, linewidth = 0.5) +
    scale_x_continuous(limits = c(0, 1.0), breaks = seq(0, 1, 0.2)) +
    labs(
      x = "Observed local duration / potential local duration",
      y = "Species-section pairs",
      title = "D  Local ranges vs potential horizons",
      subtitle = sprintf("mean = %.3f, median = %.3f; %.1f%% of %d detected pairs keep full potential extent",
                         mean_lc, med_lc, 100 * frac_one, nrow(loc_det))
    ) +
    theme_qs() +
    theme(panel.grid.major = element_line(colour = QS_FOAM, linewidth = 0.25))

  p <- patchwork::wrap_plots(p1, p2, p3, p4, ncol = 2, byrow = TRUE) +
    patchwork::plot_annotation(
      title = "Sampling effect on observed ranges (5 sections, 56 virtual species, 248 detected species-section pairs)",
      caption = paste0(
        "Potential horizons = section horizon centres inside the preset true range. Global endpoint delay/advance compares ",
        "pooled observed range with true FAD/LAD (global relative time units).\n",
        "Panel D compares observed local range with the first-to-last potential horizon range; ",
        "pairs with a single potential horizon are scored 1 when detected."
      ),
      theme = theme(
        plot.title = element_text(size = 11, face = "plain", colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    )
  save_png(p, path, width = 11.2, height = 8.2)
}


solution_y_labels <- function(solutions) {
  unname(TRUTH_PLOT_LABELS[solutions])
}


plot_method_truth_recovery <- function(truth_summary, path) {
  sol_levels <- rev(TRUTH_PLOT_SOLUTIONS)
  df <- truth_summary[truth_summary$solution %in% TRUTH_PLOT_SOLUTIONS, , drop = FALSE]
  df$solution_f <- factor(df$solution, levels = sol_levels)
  y_labels <- solution_y_labels(sol_levels)
  sol_breaks <- TRUTH_PLOT_SOLUTIONS

  pA <- ggplot(df, aes(x = kendall_tau_b_truth, y = solution_f, colour = solution)) +
    geom_segment(aes(x = 0.90, xend = kendall_tau_b_truth, y = solution_f, yend = solution_f),
                 colour = QS_FOAM, linewidth = 0.55) +
    geom_point(size = 2.3) +
    geom_text(aes(label = sprintf("%.4f", kendall_tau_b_truth)), hjust = -0.3, size = 2.35,
              colour = QS_INK, show.legend = FALSE) +
    scale_colour_manual(values = TRUTH_PLOT_COLORS, breaks = sol_breaks,
                        labels = TRUTH_PLOT_LABELS[sol_breaks], name = NULL) +
    scale_x_continuous(limits = c(0.90, 1.018), breaks = seq(0.90, 1.00, 0.02),
                       expand = expansion(mult = c(0, 0))) +
    scale_y_discrete(labels = y_labels) +
    labs(x = "Kendall tau-b with true event order (axis starts at 0.90)", y = NULL,
         title = "A  Event-order agreement with truth") +
    theme_qs() +
    theme(panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25))

  pB <- ggplot(df, aes(x = mean_abs_event_err_norm, y = solution_f, fill = solution)) +
    geom_col(width = 0.62, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.4f", mean_abs_event_err_norm)), hjust = -0.2, size = 2.35,
              colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS, breaks = sol_breaks,
                      labels = TRUTH_PLOT_LABELS[sol_breaks], name = NULL) +
    scale_x_continuous(limits = c(0, max(df$mean_abs_event_err_norm) * 1.28),
                       breaks = scales::breaks_pretty(n = 4), expand = expansion(mult = c(0, 0))) +
    scale_y_discrete(labels = y_labels) +
    labs(x = "Mean absolute error of normalized event score", y = NULL,
         title = "B  Event-score error against truth") +
    theme_qs() +
    theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(),
          panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25))

  err_long <- rbind(
    data.frame(solution_f = df$solution_f, boundary = "FAD", value = df$mean_abs_fad_err_norm, stringsAsFactors = FALSE),
    data.frame(solution_f = df$solution_f, boundary = "LAD", value = df$mean_abs_lad_err_norm, stringsAsFactors = FALSE)
  )
  err_long$boundary <- factor(err_long$boundary, levels = c("FAD", "LAD"))
  pC <- ggplot(err_long, aes(x = value, y = solution_f, colour = boundary, shape = boundary)) +
    geom_point(position = position_dodge(width = 0.45), size = 2.0, show.legend = FALSE) +
    scale_colour_manual(values = c(FAD = QS_AZURE, LAD = QS_ORANGE), guide = "none") +
    scale_shape_manual(values = c(FAD = 16, LAD = 17), guide = "none") +
    scale_x_continuous(limits = c(0, max(err_long$value) * 1.15), breaks = scales::breaks_pretty(n = 4),
                       expand = expansion(mult = c(0, 0))) +
    scale_y_discrete(labels = y_labels) +
    labs(x = "Mean absolute boundary error (normalized); circle = FAD, triangle = LAD", y = NULL,
         title = "C  FAD vs LAD boundary error") +
    theme_qs() +
    theme(panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25))

  pD <- ggplot(df, aes(x = mean_range_iou, y = solution_f, fill = solution)) +
    geom_col(width = 0.62, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.3f", mean_range_iou)), hjust = -0.2, size = 2.35,
              colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS, breaks = sol_breaks,
                      labels = TRUTH_PLOT_LABELS[sol_breaks], name = NULL) +
    scale_x_continuous(limits = c(0, 1.12), breaks = seq(0, 1, 0.25),
                       expand = expansion(mult = c(0, 0))) +
    scale_y_discrete(labels = y_labels) +
    labs(x = "Mean IoU with true range", y = NULL,
         title = "D  Taxon range overlap with truth") +
    theme_qs() +
    theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(),
          panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25))

  p <- patchwork::wrap_plots(pA, pB, pC, pD, ncol = 2, byrow = TRUE,
                             guides = "collect") +
    patchwork::plot_annotation(
      title = "Method recovery of preset true ranges (simulated 5-section dataset, 112 events, 56 species)",
      subtitle = "Five methods plus a naive pooled observed-range baseline (grey); RASC (scaled) is a supplementary scaling reported separately",
      caption = paste0(
        "All scores are normalized event quantiles on [0,1] (average-rank transform; ties preserved). ",
        "IoU = length of intersection / length of union between estimated and true normalized FAD-LAD intervals.\n",
        "The observed pooled baseline applies the min/max sampled occurrence times per species and the same normalization; it is not a method output."
      ),
      theme = theme(
        plot.title = element_text(size = 11.2, face = "plain", colour = QS_INK),
        plot.subtitle = element_text(size = 8, colour = QS_INK),
        plot.caption = element_text(size = 7.3, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    ) &
    theme(legend.position = "bottom", legend.text = element_text(colour = QS_INK))
  save_png(p, path, width = 11.8, height = 7.6)
}


plot_truth_event_scatter <- function(event_df, summary_df, path, solutions = ALL_SOLUTIONS) {
  long <- do.call(rbind, lapply(solutions, function(s) {
    data.frame(
      event_type = event_df$event_type,
      true_norm = event_df$true_norm,
      method_norm = event_df[[paste0("norm_", s)]],
      solution = s,
      stringsAsFactors = FALSE
    )
  }))
  lab_levels <- unname(TRUTH_PLOT_LABELS[solutions])
  long$solution_label <- factor(TRUTH_PLOT_LABELS[long$solution], levels = lab_levels)
  long$event_type <- factor(long$event_type, levels = c("FAD", "LAD"))
  ann <- summary_df[match(solutions, summary_df$solution), , drop = FALSE]
  ann$solution_label <- factor(TRUTH_PLOT_LABELS[ann$solution], levels = lab_levels)
  ann$lab <- sprintf("tau=%.3f  MAE=%.3f", ann$kendall_tau_b_truth, ann$mean_abs_event_err_norm)

  p <- ggplot(long, aes(x = true_norm, y = method_norm, colour = event_type, shape = event_type)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = QS_LIMESTONE, linewidth = 0.4) +
    geom_point(size = 1.25, alpha = 0.72) +
    geom_text(
      data = ann, aes(x = 0.025, y = 0.985, label = lab),
      inherit.aes = FALSE, hjust = 0, vjust = 1, size = 2.5, colour = QS_INK
    ) +
    facet_wrap(~ solution_label, ncol = 3) +
    scale_colour_manual(values = c(FAD = QS_AZURE, LAD = QS_ORANGE), name = "Event") +
    scale_shape_manual(values = c(FAD = 16, LAD = 17), name = "Event") +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
    coord_fixed(ratio = 1) +
    labs(
      x = "True normalized event quantile (0 oldest, 1 youngest)",
      y = "Method normalized event score",
      title = "Event-level recovery of true order and position",
      subtitle = "Five primary methods plus supplementary RASC (scaled); dashed line = perfect agreement with truth"
    ) +
    theme_qs() +
    theme(
      strip.text = element_text(size = 9, face = "bold", colour = QS_INK),
      panel.grid.major = element_line(colour = QS_FOAM, linewidth = 0.25),
      legend.position = "bottom"
    ) +
    guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))
  save_png(p, path, width = 10.4, height = 7.6)
}


plot_hardest_range_recovery <- function(taxon_df, path, n_show = 15L) {
  meth <- taxon_df[taxon_df$solution %in% PRIMARY_SOLUTIONS, , drop = FALSE]
  avg <- aggregate(range_iou ~ taxon + taxon_index, data = meth, FUN = mean)
  sel <- head(avg[order(avg$range_iou, avg$taxon), , drop = FALSE], n_show)
  sel$y <- rev(seq_len(nrow(sel)))
  sel <- sel[order(sel$y), , drop = FALSE]

  base <- taxon_df[taxon_df$solution == "CONOP", c(
    "taxon", "true_FAD_norm", "true_LAD_norm", "observed_FAD_norm", "observed_LAD_norm"
  )]
  series_order <- c("True range", "Observed pooled", PRIMARY_SOLUTIONS)
  offsets <- seq(-0.42, 0.42, length.out = length(series_order))
  names(offsets) <- series_order

  rows <- list()
  for (i in seq_len(nrow(sel))) {
    ti <- sel$taxon[i]
    yy <- sel$y[i]
    rows[[length(rows) + 1L]] <- data.frame(
      y = yy, yoff = yy + offsets[["True range"]],
      xmin = base$true_FAD_norm[base$taxon == ti], xmax = base$true_LAD_norm[base$taxon == ti],
      series = "True range", stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1L]] <- data.frame(
      y = yy, yoff = yy + offsets[["Observed pooled"]],
      xmin = base$observed_FAD_norm[base$taxon == ti], xmax = base$observed_LAD_norm[base$taxon == ti],
      series = "Observed pooled", stringsAsFactors = FALSE
    )
    for (s in PRIMARY_SOLUTIONS) {
      r <- taxon_df[taxon_df$solution == s & taxon_df$taxon == ti, , drop = FALSE]
      rows[[length(rows) + 1L]] <- data.frame(
        y = yy, yoff = yy + offsets[[s]],
        xmin = r$est_FAD_norm, xmax = r$est_LAD_norm,
        series = s, stringsAsFactors = FALSE
      )
    }
  }
  long <- do.call(rbind, rows)
  long$series <- factor(long$series, levels = series_order)
  cols <- c(
    "True range" = QS_INK,
    "Observed pooled" = QS_LIMESTONE,
    TRUTH_PLOT_COLORS[PRIMARY_SOLUTIONS]
  )
  widths <- setNames(c(1.25, 0.85, rep(0.8, length(PRIMARY_SOLUTIONS))), series_order)
  series_labels <- c(
    "True range" = "True range",
    "Observed pooled" = "Observed pooled",
    setNames(unname(TRUTH_PLOT_LABELS[PRIMARY_SOLUTIONS]), PRIMARY_SOLUTIONS)
  )
  sel$lab <- italic_taxon_html(sel$taxon)

  p <- ggplot(long, aes(x = xmin, xend = xmax, y = yoff, yend = yoff, colour = series)) +
    geom_segment(aes(linewidth = series), lineend = "round") +
    scale_colour_manual(values = cols, breaks = series_order,
                        labels = series_labels[series_order], name = NULL) +
    scale_linewidth_manual(values = widths, guide = "none") +
    geom_text(
      data = sel, aes(x = 1.02, y = y, label = sprintf("IoU %.2f", range_iou)),
      inherit.aes = FALSE, hjust = 0, size = 2.45, colour = QS_INK
    ) +
    annotate(
      "text", x = 1.02, y = max(sel$y) + 0.8, label = "Mean",
      hjust = 0, size = 2.45, fontface = "bold", colour = QS_INK
    ) +
    scale_x_continuous(limits = c(0, 1.14), breaks = seq(0, 1, 0.25), expand = expansion(mult = c(0, 0))) +
    scale_y_continuous(
      breaks = sel$y, labels = sel$lab,
      limits = c(0.35, max(sel$y) + 1.15), expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = "Normalized event-quantile scale (0 oldest -> 1 youngest)",
      y = NULL,
      title = "Hardest species for range recovery",
      subtitle = sprintf("%d species with lowest mean range IoU across the five primary methods", nrow(sel)),
      caption = paste0(
        "Bars show normalized FAD-LAD ranges for the true range (black), pooled observed baseline (grey) and five methods (colour);\n",
        "series are offset vertically within each species for visibility. ",
        "Right label = mean IoU of the five method ranges with the true range."
      )
    ) +
    theme_qs() +
    theme(
      axis.text.y = ggtext::element_markdown(size = 7.2, colour = QS_INK),
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.25),
      legend.position = "bottom",
      plot.caption = element_text(hjust = 0, size = 7.3, colour = QS_INK, lineheight = 1.15)
    ) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE))
  save_png(p, path, width = 9.4, height = 7.4)
}


plot_consensus_truth_accuracy <- function(consensus_summary, pairwise_by_class, path) {
  cs <- consensus_summary
  cs$consensus_class <- factor(cs$consensus_class, levels = c("unanimous", "contested", "partial_or_tied"))
  cls_labels <- c(
    unanimous = "Unanimous\n(strict same sign)",
    contested = "Contested\n(methods disagree)",
    partial_or_tied = "Partial / tied"
  )
  cs$label <- factor(cls_labels[as.character(cs$consensus_class)], levels = unname(cls_labels))
  cs$n_total <- sum(cs$n_pairs)
  cs$lab <- sprintf("n=%s (%.1f%%)", format(cs$n_pairs, big.mark = ",", scientific = FALSE),
                    100 * cs$n_pairs / cs$n_total)

  long <- rbind(
    data.frame(label = cs$label, outcome = "Majority correct", frac = cs$majority_vote_correct_rate, stringsAsFactors = FALSE),
    data.frame(label = cs$label, outcome = "Majority wrong", frac = cs$majority_vote_wrong_rate, stringsAsFactors = FALSE),
    data.frame(label = cs$label, outcome = "Majority tie", frac = cs$majority_vote_tie_rate, stringsAsFactors = FALSE)
  )
  long$outcome <- factor(long$outcome, levels = c("Majority correct", "Majority wrong", "Majority tie"))

  p1 <- ggplot(long, aes(x = label, y = frac, fill = outcome)) +
    geom_col(width = 0.62, position = position_stack(reverse = TRUE)) +
    geom_text(
      data = cs, aes(x = label, y = 1.035, label = lab),
      inherit.aes = FALSE, vjust = 0, size = 2.5, colour = QS_INK
    ) +
    scale_fill_manual(
      values = c("Majority correct" = QS_CYAN, "Majority wrong" = QS_CORAL, "Majority tie" = QS_LIMESTONE),
      name = NULL
    ) +
    scale_y_continuous(limits = c(0, 1.2), breaks = seq(0, 1, 0.25), labels = scales::percent,
                       expand = expansion(mult = c(0, 0))) +
    labs(
      x = NULL, y = "Fraction of event pairs in class",
      title = "A  Consensus classes and majority-vote accuracy"
    ) +
    theme_qs() +
    theme(
      legend.position = "bottom",
      panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.25)
    ) +
    guides(fill = guide_legend(nrow = 1))

  hb <- pairwise_by_class[pairwise_by_class$solution %in% PRIMARY_SOLUTIONS, , drop = FALSE]
  hb$class_label <- factor(
    hb$consensus_class,
    levels = c("unanimous", "contested", "partial_or_tied", "overall"),
    labels = c("Unanimous", "Contested", "Partial / tied", "Overall")
  )
  hb$solution_f <- factor(hb$solution, levels = rev(PRIMARY_SOLUTIONS))
  hb$acc_txt <- ifelse(is.na(hb$strict_accuracy), "tied", sprintf("%.2f", hb$strict_accuracy))
  hb$txt_col <- rep(QS_INK, nrow(hb))

  p2 <- ggplot(hb, aes(x = class_label, y = solution_f, fill = strict_accuracy)) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = acc_txt, colour = txt_col), size = 3.0, show.legend = FALSE) +
    scale_colour_identity() +
    scale_y_discrete(labels = unname(TRUTH_PLOT_LABELS[rev(PRIMARY_SOLUTIONS)])) +
    scale_fill_gradientn(
      colours = QS_SUNSET,
      limits = c(0.4, 1), breaks = seq(0.4, 1, 0.2), na.value = QS_LIMESTONE,
      name = NULL
    ) +
    labs(
      x = NULL, y = NULL,
      title = "B  Pairwise truth accuracy by consensus class",
      subtitle = "Strict accuracy = correct / (correct + wrong); ties are excluded from the denominator"
    ) +
    theme_minimal(base_size = 9) +
    theme(
      text = element_text(family = "sans", colour = QS_INK),
      plot.title = element_text(size = 10, face = "plain", colour = QS_INK),
      plot.subtitle = element_text(size = 7.5, colour = QS_INK),
      panel.grid = element_blank(),
      axis.text = element_text(size = 8, colour = QS_INK),
      legend.title = element_text(size = 8, colour = QS_INK),
      legend.text = element_text(size = 7.5, colour = QS_INK),
      legend.position = "right",
      legend.key.height = grid::unit(2.4, "cm"),
      legend.key.width = grid::unit(0.4, "cm")
    )

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1.05, 1.15)) +
    patchwork::plot_annotation(
      title = "Do cross-method agreement and disagreement reflect the true order?",
      caption = paste0(
        "All 6,216 event pairs; consensus class uses the five primary vectors. ",
        "Majority vote counts methods with non-tied scores; tie = equal numbers correct and wrong.\n",
        "UAM ties on 231/241 contested and 188/188 partial/tied pairs, so its contested strict accuracy uses 10 informative pairs (all correct); ",
        "the partial/tied cell is shown as 'tied' because no UAM pair is informative there."
      ),
      theme = theme(
        plot.title = element_text(size = 11.2, face = "plain", colour = QS_INK),
        plot.caption = element_text(size = 7.3, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    )
  save_png(p, path, width = 11.6, height = 5.4)
}


plot_resolution_simulation <- function(resolution_df, path) {
  df <- resolution_df
  labels <- vapply(df$solution, short_label, character(1), USE.NAMES = FALSE)
  df$label <- factor(labels, levels = labels)

  p1 <- ggplot(df, aes(x = label, y = levels_per_0.1_span)) +
    geom_col(aes(fill = solution), width = 0.62, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.1f", levels_per_0.1_span)), vjust = -0.35, size = 2.4, colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS[df$solution]) +
    scale_y_continuous(limits = c(0, max(df$levels_per_0.1_span) * 1.2),
                       breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0, 0))) +
    labs(
      x = NULL, y = "Distinct levels per 0.1 normalized span",
      title = "Resolution density",
      subtitle = sprintf("Unique normalized event-score levels per 0.1 of [0,1]; n = %d events", df$n_events[1L])
    ) +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3))

  p2 <- ggplot(df) +
    geom_segment(aes(x = label, xend = label, y = window_0.1_min_levels, yend = window_0.1_max_levels),
                 colour = QS_LIMESTONE, linewidth = 0.55) +
    geom_point(aes(x = label, y = window_0.1_median_levels, fill = solution), shape = 21, size = 2.3,
               colour = QS_INK, stroke = 0.35, show.legend = FALSE) +
    geom_text(aes(x = label, y = window_0.1_median_levels, label = sprintf("%.0f", window_0.1_median_levels)),
              vjust = -0.55, size = 2.3, colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS[df$solution]) +
    scale_y_continuous(limits = c(0, max(df$window_0.1_max_levels) * 1.2),
                       breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0, 0))) +
    labs(
      x = NULL, y = "Levels per 0.1-span window (median, min-max)",
      title = "Local resolution in sliding windows",
      subtitle = "91 windows (width 0.1, starts 0.00-0.90 step 0.01); point = median, bar = min-max"
    ) +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3))

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1.15, 1)) +
    patchwork::plot_annotation(
      title = "Resolution on the simulated 5-section dataset",
      caption = paste0(
        "Normalized span [0,1] = full composite event sequence (112 events; no absolute age scale). ",
        "Layers = distinct normalized event-score levels: events for CONOP/AEO/RASC (ranked and scaled), horizon positions for HORSE, UA zones for UAM."
      ),
      theme = theme(
        plot.title = element_text(size = 11, face = "plain", colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    )
  save_png(p, path, width = 11.2, height = 4.9)
}


plot_runtime_simulation <- function(runtime_df, path) {
  df <- runtime_df
  df$method <- factor(df$method, levels = df$method)

  p1 <- ggplot(df, aes(x = method, y = runtime_s)) +
    geom_col(aes(fill = method), width = 0.62, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.2f s", runtime_s)), vjust = -0.35, size = 2.5, colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS[as.character(df$method)]) +
    scale_y_continuous(limits = c(0, max(df$runtime_s) * 1.2),
                       breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0, 0))) +
    labs(x = NULL, y = "Wall-clock runtime (s)", title = "Total runtime") +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3))

  p2 <- ggplot(df, aes(x = method, y = runtime_per_event_ms)) +
    geom_col(aes(fill = method), width = 0.62, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.1f ms", runtime_per_event_ms)), vjust = -0.35, size = 2.5, colour = QS_INK) +
    scale_fill_manual(values = TRUTH_PLOT_COLORS[as.character(df$method)]) +
    scale_y_continuous(limits = c(0, max(df$runtime_per_event_ms) * 1.2),
                       breaks = scales::breaks_pretty(n = 5), expand = expansion(mult = c(0, 0))) +
    labs(x = NULL, y = "Runtime per event (ms)", title = "Runtime per event") +
    theme_qs() +
    theme(panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3))

  utc <- sort(unique(na.omit(df$recorded_utc)))
  dates <- substr(utc, 1L, 10L)
  date_txt <- if (length(unique(dates)) == 1L) {
    dates[1L]
  } else if (length(unique(dates)) > 1L) {
    paste(min(dates), max(dates), sep = " to ")
  } else {
    "date unknown"
  }
  p <- patchwork::wrap_plots(p1, p2, ncol = 2) +
    patchwork::plot_annotation(
      title = "Runtime of five methods on the simulated 5-section dataset",
      subtitle = "Wall-clock time from each method's summary.json; single recorded run per method",
      caption = paste0(
        "Environment: Windows 11 Pro x64 (build 26300), AMD Ryzen 9 9950X (16C/32T), ~254 GB RAM.\n",
        "Python 3.14.7 (numpy 2.5.5, pandas 3.1.1, scipy 1.18.1); CONOP/HORSE C++ cores built with Rtools 4.5 g++ 14.2.0; ",
        "R 4.5.1 used for analysis/plotting only.\n",
        "Timings: single recorded run per method on the simulated 5-section dataset (",
        date_txt, " UTC); not a controlled benchmark."
      ),
      theme = theme(
        plot.title = element_text(size = 11, face = "plain", colour = QS_INK),
        plot.subtitle = element_text(size = 8, colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.18)
      )
    )
  save_png(p, path, width = 10.8, height = 5.6)
}
