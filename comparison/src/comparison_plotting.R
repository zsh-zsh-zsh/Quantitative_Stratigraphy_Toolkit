## Comparison diagnostic figures (R/ggplot2).
library(ggplot2)
library(patchwork)

## Shared project palette (extracted from manuscript/other/color pick/palette.json).
QS_INK <- "#1B1D3A"        # Ink Indigo
QS_LIMESTONE <- "#8E888E"  # Limestone
QS_FOAM <- "#D8DFEE"       # Sea Foam
QS_GOLD <- "#F4C14A"       # Sun Gold
QS_ORANGE <- "#F28A4B"     # Sunset Orange
QS_CORAL <- "#E4614F"      # Sunset Coral
QS_ROSE <- "#C47B82"       # Dusk Rose
QS_PLUM <- "#8B74A6"       # Dusk Plum
QS_AZURE <- "#2E77A3"      # Sea Azure
QS_CYAN <- "#4E9CBD"       # Wave Cyan
QS_DEEP <- "#2B4A68"       # Deep Sea
QS_TERRACOTTA <- "#8E5444" # Terracotta
QS_SUNSET <- c("#8B74A6", "#C47B82", "#E4614F", "#F28A4B", "#F4C14A")
QS_OCEAN <- c("#D8DFEE", "#4E9CBD", "#2E77A3", "#2B4A68")

METHOD_COLORS <- c(
  CONOP = QS_DEEP,
  HORSE = QS_TERRACOTTA,
  UAM = QS_CYAN,
  AEO = QS_PLUM,
  RASC_ranked = QS_CORAL
)
METHOD_SHAPES <- c(
  CONOP = 16,
  HORSE = 15,
  UAM = 18,
  AEO = 17,
  RASC_ranked = 6
)


short_label <- function(sol) {
  if (sol == "RASC_ranked") return("RASC\n(ranked)")
  if (sol == "RASC_scaled") return("RASC\n(scaled)")
  sol
}


legend_label <- function(sol) {
  if (sol == "RASC_ranked") return("RASC (ranked)")
  if (sol == "RASC_scaled") return("RASC (scaled)")
  sol
}


escape_html <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub(">", "&gt;", x, fixed = TRUE)
  x
}


italic_event_html <- function(label) {
  vapply(as.character(label), function(lbl) {
    parts <- strsplit(lbl, "|", fixed = TRUE)[[1L]]
    if (length(parts) == 2L) {
      paste0(parts[1L], "|<i>", escape_html(parts[2L]), "</i>")
    } else {
      paste0("<i>", escape_html(parts[1L]), "</i>")
    }
  }, character(1), USE.NAMES = FALSE)
}


wrap_section_id <- function(x, width = 10L) {
  vapply(as.character(x), function(s) {
    if (nchar(s) <= width) return(s)
    starts <- seq(1L, nchar(s), by = width)
    chunks <- vapply(starts, function(i) {
      substr(s, i, min(nchar(s), i + width - 1L))
    }, character(1))
    paste(chunks, collapse = "\n")
  }, character(1), USE.NAMES = FALSE)
}


theme_qs <- function(base_size = 9) {
  theme_classic(base_size = base_size) +
    theme(
      text = element_text(family = "sans", colour = QS_INK),
      plot.title = element_text(size = 10, face = "plain", colour = QS_INK),
      plot.subtitle = element_text(size = 8, colour = QS_INK),
      axis.title = element_text(size = 9, colour = QS_INK),
      axis.text = element_text(size = 8, colour = QS_INK),
      axis.line = element_line(colour = QS_LIMESTONE, linewidth = 0.3),
      axis.ticks = element_line(colour = QS_LIMESTONE, linewidth = 0.3),
      legend.text = element_text(size = 8, colour = QS_INK),
      legend.title = element_text(size = 8, colour = QS_INK),
      legend.key = element_blank(),
      strip.background = element_blank(),
      strip.text = element_text(size = 9, face = "bold", colour = QS_INK),
      panel.grid.minor = element_blank()
    )
}


save_png <- function(plot, path, width, height, res = 170) {
  ragg::agg_png(
    filename = path,
    width = width,
    height = height,
    units = "in",
    res = res,
    background = "white"
  )
  on.exit(grDevices::dev.off(), add = TRUE)
  print(plot)
}


tau_scale_limits <- function(tau_mat) {
  off <- tau_mat[upper.tri(tau_mat)]
  off <- off[is.finite(off)]
  if (!length(off)) return(c(0, 1))
  lo <- floor((min(off) - 0.02) * 20) / 20
  c(max(0, min(lo, 0.95)), 1)
}


tau_scale_breaks <- function(limits) {
  unique(round(seq(limits[1], limits[2], length.out = 4), 2))
}


plot_tau_matrix <- function(tau_mat, path, title) {
  labels <- vapply(rownames(tau_mat), short_label, character(1), USE.NAMES = FALSE)
  n <- length(labels)
  df <- data.frame(
    row = rep(seq_len(n), times = n),
    col = rep(seq_len(n), each = n),
    value = as.vector(tau_mat)
  )
  df$x <- factor(labels[df$col], levels = labels)
  df$y <- factor(labels[df$row], levels = rev(labels))
  df$txt_col <- rep(QS_INK, nrow(df))
  tau_lims <- tau_scale_limits(tau_mat)

  p <- ggplot(df, aes(x = x, y = y, fill = value)) +
    geom_tile(colour = "white", linewidth = 0.5) +
    geom_text(
      aes(label = sprintf("%.2f", value), colour = txt_col),
      size = 3.0,
      show.legend = FALSE
    ) +
    scale_colour_identity() +
    scale_fill_gradientn(
      colours = QS_SUNSET,
      limits = tau_lims,
      breaks = tau_scale_breaks(tau_lims),
      na.value = QS_LIMESTONE,
      name = "Kendall tau-b\n(event score vectors)"
    ) +
    coord_fixed() +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 9) +
    theme(
      text = element_text(family = "sans", colour = QS_INK),
      plot.title = element_text(size = 10, face = "plain", colour = QS_INK),
      panel.grid = element_blank(),
      axis.text.x = element_text(size = 8, colour = QS_INK),
      axis.text.y = element_text(size = 8, colour = QS_INK),
      legend.title = element_text(size = 8, colour = QS_INK),
      legend.text = element_text(size = 7.5, colour = QS_INK),
      legend.key.height = grid::unit(0.65, "cm"),
      legend.key.width = grid::unit(0.32, "cm")
    )
  save_png(p, path, width = 6.6, height = 5.6)
}


plot_stratigraphic_consistency <- function(metrics_df, path, title) {
  df <- metrics_df
  n <- nrow(df)
  df$y <- rev(seq_len(n))
  df$sat <- df$constraint_strict_satisfaction_rate
  df$tie <- df$constraint_tie_rate
  df$vio <- df$constraint_violation_rate
  df$conc <- df$local_pair_concordance_rate
  df$ltie <- df$local_pair_tie_rate
  df$disc <- df$local_pair_discordance_rate

  rect1 <- rbind(
    data.frame(y = df$y, xmin = 0, xmax = df$sat, component = "strictly satisfied"),
    data.frame(y = df$y, xmin = df$sat, xmax = df$sat + df$tie, component = "tied"),
    data.frame(y = df$y, xmin = df$sat + df$tie, xmax = 1, component = "violated")
  )
  rect1$component <- factor(rect1$component, levels = c("strictly satisfied", "tied", "violated"))
  ann1 <- df[vapply(seq_len(n), function(i) df$vio[i] >= 0.01 || df$tie[i] >= 0.01, logical(1)), , drop = FALSE]
  ann1$annot <- ifelse(ann1$vio >= 0.01, sprintf("%.1f%%", 100 * ann1$vio), sprintf("%.1f%%", 100 * ann1$tie))
  ann1$annot_col <- ifelse(ann1$vio >= 0.01, QS_TERRACOTTA, QS_INK)

  p1 <- ggplot(rect1) +
    geom_rect(aes(xmin = xmin, xmax = xmax, ymin = y - 0.31, ymax = y + 0.31, fill = component)) +
    scale_fill_manual(
      values = c("strictly satisfied" = QS_CYAN, "tied" = QS_LIMESTONE, "violated" = QS_CORAL),
      name = NULL,
      drop = FALSE
    ) +
    geom_text(
      data = ann1,
      aes(x = 1.012, y = y, label = annot, colour = annot_col),
      hjust = 0, vjust = 0.5, size = 2.5, inherit.aes = FALSE
    ) +
    scale_colour_identity() +
    scale_x_continuous(
      limits = c(0, 1.15), breaks = seq(0, 1, 0.25),
      labels = scales::percent, expand = expansion(mult = c(0, 0))
    ) +
    scale_y_continuous(
      breaks = df$y, labels = df$label,
      limits = c(0.4, n + 0.6), expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = "Fraction of constraint edges FAD_k -> LAD_i",
      y = NULL,
      title = sprintf("Precedence-constraint edges (n=%d)", as.integer(df$constraint_edges[1L]))
    ) +
    theme_qs() +
    theme(
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.3),
      legend.position = "bottom",
      legend.direction = "horizontal",
      axis.text.y = element_text(size = 8)
    ) +
    guides(fill = guide_legend(nrow = 1))

  rect2 <- rbind(
    data.frame(y = df$y, xmin = 0, xmax = df$conc, component = "concordant"),
    data.frame(y = df$y, xmin = df$conc, xmax = df$conc + df$ltie, component = "tied"),
    data.frame(y = df$y, xmin = df$conc + df$ltie, xmax = 1, component = "discordant")
  )
  rect2$component <- factor(rect2$component, levels = c("concordant", "tied", "discordant"))
  ann2 <- df[df$disc >= 0.005, , drop = FALSE]
  ann2$annot <- sprintf("%.1f%%", 100 * ann2$disc)

  p2 <- ggplot(rect2) +
    geom_rect(aes(xmin = xmin, xmax = xmax, ymin = y - 0.31, ymax = y + 0.31, fill = component)) +
    scale_fill_manual(
      values = c("concordant" = QS_CYAN, "tied" = QS_LIMESTONE, "discordant" = QS_CORAL),
      name = NULL,
      drop = FALSE
    ) +
    geom_text(
      data = ann2,
      aes(x = 1.012, y = y, label = annot),
      hjust = 0, vjust = 0.5, size = 2.5, colour = QS_TERRACOTTA, inherit.aes = FALSE
    ) +
    scale_x_continuous(
      limits = c(0, 1.15), breaks = seq(0, 1, 0.25),
      labels = scales::percent, expand = expansion(mult = c(0, 0))
    ) +
    scale_y_continuous(
      breaks = df$y, labels = df$label,
      limits = c(0.4, n + 0.6), expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = "Fraction of observed local strict event pairs",
      y = NULL,
      title = sprintf("Local event-order pairs (n=%d)", as.integer(df$local_pairs_total[1L]))
    ) +
    theme_qs() +
    theme(
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.3),
      legend.position = "bottom",
      legend.direction = "horizontal",
      axis.text.y = element_blank(),
      axis.ticks.y = element_blank()
    ) +
    guides(fill = guide_legend(nrow = 1))

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1.05, 1)) +
    patchwork::plot_annotation(
      title = title,
      theme = theme(plot.title = element_text(size = 11, face = "plain", colour = QS_INK))
    )
  save_png(p, path, width = 12.2, height = 4.8)
}


plot_event_rank_spread <- function(event_df, primary, path, title, top_n = 10L) {
  stds <- event_df$primary_std_norm
  med <- median(stds)
  p95 <- p95_type7(stds)

  p1 <- ggplot(data.frame(sd = stds), aes(x = sd)) +
    geom_histogram(bins = 28, fill = QS_FOAM, colour = QS_AZURE, linewidth = 0.25) +
    geom_vline(xintercept = med, linetype = "dashed", colour = QS_INK, linewidth = 0.4) +
    geom_vline(xintercept = p95, linetype = "dotted", colour = QS_TERRACOTTA, linewidth = 0.45) +
    annotate(
      "text", x = med, y = Inf, label = sprintf("median=%.3f", med),
      hjust = -0.05, vjust = 1.35, size = 2.6, colour = QS_INK
    ) +
    annotate(
      "text", x = p95, y = Inf, label = sprintf("p95=%.3f", p95),
      hjust = 1.05, vjust = 2.6, size = 2.6, colour = QS_TERRACOTTA
    ) +
    labs(
      x = "Across-method SD of normalized age quantile",
      y = "Number of events",
      title = sprintf("Event-level spread across 5 methods (n=%d)", nrow(event_df))
    ) +
    theme_qs() +
    theme(panel.grid.major = element_line(colour = QS_FOAM, linewidth = 0.3))

  top <- event_df[order(-event_df$primary_std_norm, -event_df$primary_range_norm), , drop = FALSE]
  top <- top[seq_len(min(top_n, nrow(top))), , drop = FALSE]
  top$y <- rev(seq_len(nrow(top)))
  top$y_label <- italic_event_html(top$event_label)

  long <- do.call(rbind, lapply(primary, function(sol) {
    data.frame(
      y = top$y,
      value = top[[paste0("norm_", sol)]],
      sol = sol,
      stringsAsFactors = FALSE
    )
  }))
  long$sol <- factor(long$sol, levels = primary)

  sol_labels <- vapply(primary, legend_label, character(1), USE.NAMES = FALSE)

  p2 <- ggplot() +
    geom_segment(
      data = top,
      aes(x = primary_min_norm, xend = primary_max_norm, y = y, yend = y),
      colour = QS_LIMESTONE, linewidth = 0.9, lineend = "round"
    ) +
    geom_point(
      data = long,
      aes(x = value, y = y, colour = sol, shape = sol),
      size = 2.2
    ) +
    scale_colour_manual(values = METHOD_COLORS[primary], breaks = primary, labels = sol_labels, name = NULL) +
    scale_shape_manual(values = METHOD_SHAPES[primary], breaks = primary, labels = sol_labels, name = NULL) +
    scale_y_continuous(
      breaks = top$y, labels = top$y_label,
      expand = expansion(add = 0.55)
    ) +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
    labs(
      x = "Normalized age quantile (0 = oldest, 1 = youngest)",
      y = NULL,
      title = sprintf("Top %d events with largest cross-method spread", nrow(top))
    ) +
    theme_qs() +
    theme(
      axis.text.y = ggtext::element_markdown(size = 7.5, colour = QS_INK, lineheight = 0.9),
      panel.grid.major.x = element_line(colour = QS_FOAM, linewidth = 0.3),
      legend.position = "bottom"
    ) +
    guides(
      colour = guide_legend(nrow = 1),
      shape = guide_legend(nrow = 1)
    )

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1, 1.25), guides = "collect") +
    patchwork::plot_annotation(
      title = title,
      theme = theme(plot.title = element_text(size = 11, face = "plain", colour = QS_INK))
    ) &
    theme(legend.position = "bottom", legend.text = element_text(colour = QS_INK))
  save_png(p, path, width = 12.6, height = 5.1)
}


plot_section_consistency_heatmap <- function(section_df, path, title, label) {
  section_levels <- unique(as.character(section_df$section_id))
  wrapped_sections <- wrap_section_id(section_levels)
  method_levels <- unname(vapply(ALL_SOLUTIONS, function(s) SOLUTION_LABELS[[s]], character(1)))

  df <- section_df
  df$x <- factor(wrap_section_id(df$section_id), levels = wrapped_sections)
  df$y <- factor(df$label, levels = rev(method_levels))
  df$value <- df$section_tau_b
  df$txt <- ifelse(is.na(df$value), "NA", sprintf("%.2f", df$value))
  df$txt_col <- rep(QS_INK, nrow(df))

  p <- ggplot(df, aes(x = x, y = y, fill = value)) +
    geom_tile(colour = "white", linewidth = 0.5) +
    geom_text(aes(label = txt, colour = txt_col), size = 2.8, show.legend = FALSE) +
    scale_colour_identity() +
    scale_fill_gradientn(
      colours = QS_SUNSET,
      limits = c(0, 1),
      breaks = seq(0, 1, 0.2),
      na.value = QS_LIMESTONE,
      name = "Kendall tau-b\n(per section)"
    ) +
    labs(
      title = title,
      subtitle = "Kendall tau-b between method event scores and observed local horizon within each section",
      x = "Section",
      y = NULL
    ) +
    theme_minimal(base_size = 9) +
    theme(
      text = element_text(family = "sans", colour = QS_INK),
      plot.title = element_text(size = 10, face = "plain", colour = QS_INK),
      plot.subtitle = element_text(size = 8, colour = QS_INK),
      panel.grid = element_blank(),
      axis.text.x = element_text(size = 7.5, colour = QS_INK, angle = 35, hjust = 1, vjust = 1, lineheight = 0.9),
      axis.text.y = element_text(size = 8, colour = QS_INK),
      legend.title = element_text(size = 8, colour = QS_INK),
      legend.text = element_text(size = 7.5, colour = QS_INK),
      legend.key.height = grid::unit(0.65, "cm"),
      legend.key.width = grid::unit(0.32, "cm")
    )
  n_sections <- length(section_levels)
  save_png(p, path, width = max(7.0, 3.0 + 0.55 * n_sections), height = 3.8)
}


plot_disagreement_structure <- function(event_df, path, title, label) {
  df <- event_df
  df$event_type <- factor(df$event_type, levels = c("FAD", "LAD"))
  et_med <- aggregate(primary_std_norm ~ event_type, data = df, FUN = median)
  et_top <- aggregate(primary_std_norm ~ event_type, data = df, FUN = max)
  et_ann <- merge(et_med, et_top, by = "event_type", suffixes = c("_med", "_top"))
  et_ann$y <- et_ann$primary_std_norm_top + 0.015
  et_ann$event_type <- factor(et_ann$event_type, levels = c("FAD", "LAD"))
  et_ann$lab <- sprintf("median=%.3f", et_ann$primary_std_norm_med)

  p1 <- ggplot(df, aes(x = event_type, y = primary_std_norm)) +
    geom_violin(aes(fill = event_type), trim = FALSE, width = 0.68, alpha = 0.5, colour = NA) +
    geom_boxplot(width = 0.16, outlier.shape = NA, fill = "white", colour = QS_INK, linewidth = 0.35) +
    geom_text(
      data = et_ann,
      aes(x = event_type, y = y, label = lab),
      inherit.aes = FALSE, vjust = 0, size = 2.6, colour = QS_INK
    ) +
    scale_fill_manual(values = c(FAD = QS_AZURE, LAD = QS_ORANGE)) +
    labs(
      x = "Event type",
      y = "Across-method SD of normalized\nage quantile",
      title = "Disagreement by event type"
    ) +
    theme_qs() +
    theme(
      legend.position = "none",
      panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3)
    )

  long <- do.call(rbind, lapply(PRIMARY_SOLUTIONS, function(s) {
    v <- df[[paste0("norm_", s)]]
    data.frame(
      sol = s,
      label = SOLUTION_LABELS[[s]],
      dev = abs(v - df$primary_mean_norm),
      stringsAsFactors = FALSE
    )
  }))
  long$sol <- factor(long$sol, levels = PRIMARY_SOLUTIONS)

  p2 <- ggplot(long, aes(x = sol, y = dev)) +
    geom_violin(aes(fill = sol), trim = FALSE, width = 0.68, alpha = 0.5, colour = NA) +
    geom_boxplot(width = 0.16, outlier.shape = NA, fill = "white", colour = QS_INK, linewidth = 0.35) +
    stat_summary(fun = mean, geom = "point", shape = 23, size = 1.6, fill = "white", colour = QS_INK) +
    scale_fill_manual(values = METHOD_COLORS[PRIMARY_SOLUTIONS]) +
    scale_x_discrete(labels = function(x) vapply(x, short_label, character(1))) +
    labs(
      x = NULL,
      y = "|Method score - 5-method mean|\n(normalized quantile)",
      title = "Deviation from 5-method mean"
    ) +
    theme_qs() +
    theme(
      legend.position = "none",
      panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3)
    )

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1, 1.35)) +
    patchwork::plot_annotation(
      title = title,
      theme = theme(plot.title = element_text(size = 11, face = "plain", colour = QS_INK))
    )
  save_png(p, path, width = 10.0, height = 4.3)
}


plot_s5_s10_stability <- function(event5, event10, stability_df, path) {
  m <- match(event5$event_label, event10$event_label)
  if (anyNA(m)) stop("S5 event labels are not a subset of S10")
  label_levels <- unname(vapply(ALL_SOLUTIONS, function(s) SOLUTION_LABELS[[s]], character(1)))
  long <- do.call(rbind, lapply(ALL_SOLUTIONS, function(sol) {
    data.frame(
      solution = sol,
      label = SOLUTION_LABELS[[sol]],
      norm5 = event5[[paste0("norm_", sol)]],
      norm10 = event10[[paste0("norm_", sol)]][m],
      stringsAsFactors = FALSE
    )
  }))
  long$label <- factor(long$label, levels = label_levels)
  ann <- stability_df
  ann$label <- factor(ann$label, levels = label_levels)
  ann$text <- sprintf("tau=%.3f\nmean|shift|=%.3f", ann$kendall_tau_b, ann$mean_abs_norm_shift)

  p <- ggplot(long, aes(x = norm5, y = norm10)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = QS_LIMESTONE, linewidth = 0.4) +
    geom_point(alpha = 0.35, size = 0.8, colour = QS_AZURE) +
    geom_text(
      data = ann,
      aes(x = 0.02, y = 0.98, label = text),
      inherit.aes = FALSE, hjust = 0, vjust = 1, size = 2.7,
      lineheight = 0.9, colour = QS_INK
    ) +
    facet_wrap(~label, ncol = 3) +
    coord_fixed(ratio = 1, xlim = c(0, 1), ylim = c(0, 1)) +
    scale_x_continuous(breaks = seq(0, 1, 0.25)) +
    scale_y_continuous(breaks = seq(0, 1, 0.25)) +
    labs(
      x = "S5 normalized event score",
      y = "S10 normalized event score",
      title = sprintf("S5 -> S10 event-score stability on the %d shared events", length(m)),
      subtitle = "Dashed line = identical normalized score"
    ) +
    theme_qs() +
    theme(
      panel.grid.major = element_line(colour = QS_FOAM, linewidth = 0.25),
      strip.text = element_text(size = 9, face = "bold", colour = QS_INK)
    )
  save_png(p, path, width = 8.6, height = 5.8)
}


plot_resolution_comparison <- function(resolution_df, path) {
  labels <- vapply(resolution_df$solution, short_label, character(1), USE.NAMES = FALSE)
  base <- data.frame(
    solution = resolution_df$solution,
    label = labels,
    stringsAsFactors = FALSE
  )
  long_a <- rbind(
    data.frame(base, dataset = "S5",
               value = resolution_df$levels_per_0.1_span_5sections,
               annot = sprintf("%.1f", resolution_df$levels_per_0.1_span_5sections),
               stringsAsFactors = FALSE),
    data.frame(base, dataset = "S10",
               value = resolution_df$levels_per_0.1_span_10sections,
               annot = sprintf("%.1f", resolution_df$levels_per_0.1_span_10sections),
               stringsAsFactors = FALSE)
  )
  long_a$label <- factor(long_a$label, levels = labels)
  long_a$dataset <- factor(long_a$dataset, levels = c("S5", "S10"))
  ymax_a <- max(long_a$value) * 1.22

  p1 <- ggplot(long_a, aes(x = label, y = value, fill = dataset)) +
    geom_col(position = position_dodge(width = 0.78), width = 0.72) +
    geom_text(
      aes(label = annot),
      position = position_dodge(width = 0.78),
      vjust = -0.35, size = 2.35, colour = QS_INK
    ) +
    scale_fill_manual(values = c(S5 = QS_CYAN, S10 = QS_DEEP), name = NULL) +
    scale_y_continuous(
      limits = c(0, ymax_a), breaks = scales::breaks_pretty(n = 5),
      expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = NULL, y = "Distinguishable layers per 0.1 normalized span",
      title = "Resolution density",
      subtitle = "Unique event-score levels per 0.1 of the normalized composite span [0,1]"
    ) +
    theme_qs() +
    theme(
      panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3),
      legend.position = "bottom"
    ) +
    guides(fill = guide_legend(nrow = 1))

  long_b <- rbind(
    data.frame(base, dataset = "S5",
               med = resolution_df$window_0.1_median_levels_5sections,
               lo = resolution_df$window_0.1_min_levels_5sections,
               hi = resolution_df$window_0.1_max_levels_5sections,
               stringsAsFactors = FALSE),
    data.frame(base, dataset = "S10",
               med = resolution_df$window_0.1_median_levels_10sections,
               lo = resolution_df$window_0.1_min_levels_10sections,
               hi = resolution_df$window_0.1_max_levels_10sections,
               stringsAsFactors = FALSE)
  )
  long_b$label <- factor(long_b$label, levels = labels)
  long_b$dataset <- factor(long_b$dataset, levels = c("S5", "S10"))
  ymax_b <- max(long_b$hi) * 1.22

  p2 <- ggplot(long_b, aes(x = label, y = med, group = dataset)) +
    geom_linerange(
      aes(ymin = lo, ymax = hi),
      position = position_dodge(width = 0.72), colour = QS_LIMESTONE, linewidth = 0.5
    ) +
    geom_point(
      aes(fill = dataset),
      position = position_dodge(width = 0.72), shape = 21, size = 2.2,
      colour = QS_INK, stroke = 0.35, show.legend = FALSE
    ) +
    geom_text(
      aes(y = med, label = sprintf("%.0f", med)),
      position = position_dodge(width = 0.72),
      vjust = -0.6, size = 2.3, colour = QS_INK, show.legend = FALSE
    ) +
    scale_fill_manual(values = c(S5 = QS_CYAN, S10 = QS_DEEP), name = NULL) +
    scale_y_continuous(
      limits = c(0, ymax_b), breaks = scales::breaks_pretty(n = 5),
      expand = expansion(mult = c(0, 0))
    ) +
    labs(
      x = NULL, y = "Layers per 0.1-span window (median, min-max)",
      title = "Local resolution in sliding windows",
      subtitle = "91 windows (width 0.1, starts 0.00-0.90 step 0.01); point = median, bar = min-max"
    ) +
    theme_qs() +
    theme(
      panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3),
      legend.position = "bottom"
    ) +
    guides(fill = guide_legend(nrow = 1))

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, widths = c(1.12, 1), guides = "collect") +
    patchwork::plot_annotation(
      title = "Resolution: distinguishable layers per unit normalized stratigraphic span (S5 vs S10)",
      caption = paste0(
        "Normalized span [0,1] = full composite event sequence (no absolute age scale); ",
        "layers = distinct event-score levels: events for CONOP/AEO/RASC, horizon positions for HORSE, UA zones for UAM."
      ),
      theme = theme(
        plot.title = element_text(size = 11, face = "plain", colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.15)
      )
    ) &
    theme(legend.position = "bottom")
  save_png(p, path, width = 11.2, height = 5.0)
}


plot_runtime_efficiency <- function(runtime_df, path) {
  method_levels <- runtime_df$method
  make_panel <- function(y5, y10, ylab, title, fmt, breaks, limits) {
    long <- rbind(
      data.frame(method = method_levels, x = seq_along(method_levels), dataset = "S5",
                 value = y5, stringsAsFactors = FALSE),
      data.frame(method = method_levels, x = seq_along(method_levels), dataset = "S10",
                 value = y10, stringsAsFactors = FALSE)
    )
    long$x <- long$x + ifelse(long$dataset == "S5", -0.16, 0.16)
    long$dataset <- factor(long$dataset, levels = c("S5", "S10"))
    long$lab <- sprintf(fmt, long$value)
    seg <- data.frame(
      x5 = seq_along(method_levels) - 0.16,
      x10 = seq_along(method_levels) + 0.16,
      y = y5,
      yend = y10
    )
    ggplot() +
      geom_segment(
        data = seg,
        aes(x = x5, xend = x10, y = y, yend = yend),
        colour = QS_LIMESTONE, linewidth = 0.45
      ) +
      geom_point(
        data = long,
        aes(x = x, y = value, colour = dataset, shape = dataset),
        size = 2.6
      ) +
      geom_text(
        data = long[long$dataset == "S5", , drop = FALSE],
        aes(x = x, y = value, label = lab),
        vjust = -0.95, size = 2.3, colour = QS_INK
      ) +
      geom_text(
        data = long[long$dataset == "S10", , drop = FALSE],
        aes(x = x, y = value, label = lab),
        vjust = 1.75, size = 2.3, colour = QS_INK
      ) +
      scale_colour_manual(values = c(S5 = QS_CYAN, S10 = QS_DEEP), name = NULL) +
      scale_shape_manual(values = c(S5 = 16, S10 = 17), name = NULL) +
      scale_x_continuous(
        breaks = seq_along(method_levels), labels = method_levels,
        limits = c(0.35, length(method_levels) + 0.65), expand = expansion(mult = c(0, 0))
      ) +
      scale_y_log10(
        limits = limits, breaks = breaks, labels = format(breaks, trim = TRUE),
        expand = expansion(mult = c(0.02, 0.06))
      ) +
      labs(x = NULL, y = ylab, title = title) +
      theme_qs() +
      theme(
        panel.grid.major.y = element_line(colour = QS_FOAM, linewidth = 0.3),
        legend.position = "bottom"
      ) +
      guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))
  }

  p1 <- make_panel(
    runtime_df$runtime_5sections_s, runtime_df$runtime_10sections_s,
    "Wall-clock runtime (s, log scale)", "Total runtime",
    "%.1f s", c(1, 2, 5, 10, 20, 50, 100), c(1, 100)
  )
  p2 <- make_panel(
    runtime_df$runtime_per_event_ms_5sections, runtime_df$runtime_per_event_ms_10sections,
    "Runtime per event (ms, log scale)", "Runtime per event",
    "%.1f ms", c(5, 10, 20, 50, 100, 200), c(3, 300)
  )

  p <- patchwork::wrap_plots(p1, p2, ncol = 2, guides = "collect") +
    patchwork::plot_annotation(
      title = "Runtime efficiency of five methods (S5 vs S10)",
      subtitle = "Wall-clock time from each method's summary.json (log scale); single recorded run per method",
      caption = paste0(
        "Environment: Windows 11 Pro x64 (build 26300), AMD Ryzen 9 9950X (16C/32T), ~254 GB RAM; ",
        "Python 3.14.7 (numpy 2.5.5, pandas 3.1.1, scipy 1.18.1).\n",
        "CONOP/HORSE C++ cores built with Rtools 4.5 g++ 14.2.0; R 4.5.1 used for comparison/plotting only.\n",
        "Timings: single recorded run per method in summary.json (2026-12-18 UTC); not a controlled benchmark."
      ),
      theme = theme(
        plot.title = element_text(size = 11, face = "plain", colour = QS_INK),
        plot.subtitle = element_text(size = 8, colour = QS_INK),
        plot.caption = element_text(size = 7.4, colour = QS_INK, hjust = 0, lineheight = 1.18)
      )
    ) &
    theme(legend.position = "bottom")
  save_png(p, path, width = 10.8, height = 5.3)
}
