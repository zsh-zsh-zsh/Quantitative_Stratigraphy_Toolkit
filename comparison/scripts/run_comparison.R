## Run the five-method comparison on existing example outputs (R version).

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) < 1L) stop("Run this script with Rscript")
script_path <- normalizePath(sub("^--file=", "", script_arg[1L]), winslash = "/", mustWork = TRUE)
comparison_dir <- dirname(dirname(script_path))
root <- dirname(comparison_dir)
src_dir <- file.path(comparison_dir, "src")
source(file.path(src_dir, "comparison_core.R"))
source(file.path(src_dir, "comparison_plotting.R"))

args <- commandArgs(trailingOnly = TRUE)
tags <- c("5sections", "10sections")
out_root <- file.path(comparison_dir, "results")
i <- 1L
while (i <= length(args)) {
  if (args[i] == "--tags") {
    i <- i + 1L
    tags <- character(0)
    while (i <= length(args) && !startsWith(args[i], "--")) {
      tags <- c(tags, args[i])
      i <- i + 1L
    }
    if (!length(tags)) stop("--tags requires at least one tag")
  } else if (args[i] == "--out-root") {
    if (i + 1L > length(args)) stop("--out-root requires a path")
    out_root <- args[i + 1L]
    i <- i + 2L
  } else {
    stop(paste("Unknown argument:", args[i]))
  }
}

run_label <- function(tag) {
  if (endsWith(tag, "sections")) {
    return(paste0("S", substr(tag, 1L, nchar(tag) - nchar("sections"))))
  }
  tag
}

write_table <- function(df, path) {
  write.csv(df, path, row.names = FALSE, na = "", quote = FALSE)
}

write_json_file <- function(summary, path) {
  jsonlite::write_json(
    summary, path,
    auto_unbox = TRUE,
    pretty = TRUE,
    digits = NA,
    dataframe = "rows",
    na = "null",
    null = "null"
  )
}

dir.create(out_root, recursive = TRUE, showWarnings = FALSE)
res_list <- list()

for (tag in tags) {
  t0 <- proc.time()[["elapsed"]]
  res <- compare_run(root, tag)
  res_list[[tag]] <- res
  summary <- res$summary
  run_dir <- file.path(out_root, paste0("example_", tag))
  tables <- file.path(run_dir, "tables")
  figures <- file.path(run_dir, "figures")
  dir.create(tables, recursive = TRUE, showWarnings = FALSE)
  dir.create(figures, recursive = TRUE, showWarnings = FALSE)

  write_table(res$metrics_df, file.path(tables, "method_metrics.csv"))
  write_table(res$tau_df, file.path(tables, "pairwise_kendall_tau.csv"))
  write_table(res$event_df, file.path(tables, "event_scores_all_methods.csv"))
  write_table(res$taxon_df, file.path(tables, "taxon_scores_all_methods.csv"))
  write_table(res$top_disagreement_df, file.path(tables, "top_disagreement_events.csv"))
  write_table(res$section_df, file.path(tables, "section_consistency.csv"))
  write_table(res$event_type_df, file.path(tables, "event_type_summary.csv"))
  write_table(res$extremeness_df, file.path(tables, "method_extremeness.csv"))

  label <- run_label(tag)
  plot_tau_matrix(
    res$tau_mat, file.path(figures, "pairwise_kendall_tau.png"),
    sprintf("Pairwise event-order agreement (%s, %d events)", label, summary$n_events)
  )
  plot_stratigraphic_consistency(
    res$metrics_df, file.path(figures, "stratigraphic_consistency.png"),
    sprintf("Stratigraphic consistency of six event-score vectors (%s)", label)
  )
  plot_event_rank_spread(
    res$event_df, PRIMARY_SOLUTIONS, file.path(figures, "event_rank_spread.png"),
    sprintf("Cross-method event-score spread (%s)", label)
  )
  plot_section_consistency_heatmap(
    res$section_df, file.path(figures, "section_consistency_heatmap.png"),
    sprintf("Per-section event-order consistency (%s)", label), label
  )
  plot_disagreement_structure(
    res$event_df, file.path(figures, "disagreement_structure.png"),
    sprintf("Disagreement structure and method extremeness (%s)", label), label
  )

  write_json_file(summary, file.path(run_dir, "summary.json"))
  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf(
    "[%s] events=%d edges=%d local_pairs=%d unanimous=%.3f contested=%.3f (%.1fs) -> %s\n",
    tag, summary$n_events, summary$n_constraint_edges,
    res$metrics_df$local_pairs_total[1L],
    summary$consensus$unanimous_strict_fraction,
    summary$consensus$contested_fraction,
    elapsed, run_dir
  ))
  for (sol in ALL_SOLUTIONS) {
    row <- res$metrics_df[res$metrics_df$solution == sol, , drop = FALSE]
    cat(sprintf(
      "  %-12s sat=%.4f viol=%.4f disc_strict=%.4f local_tie=%.4f event_tie=%.4f\n",
      sol,
      row$constraint_strict_satisfaction_rate,
      row$constraint_violation_rate,
      row$local_strict_discordance_rate,
      row$local_pair_tie_rate,
      row$event_tie_pair_fraction
    ))
  }
  cat("  tau:\n")
  print(round(res$tau_mat, 3))
}

if (all(c("5sections", "10sections") %in% names(res_list))) {
  t0 <- proc.time()[["elapsed"]]
  stab <- build_stability_table(
    res_list[["5sections"]]$event_df,
    res_list[["10sections"]]$event_df
  )
  write_table(stab, file.path(out_root, "s5_to_s10_stability.csv"))
  plot_s5_s10_stability(
    res_list[["5sections"]]$event_df,
    res_list[["10sections"]]$event_df,
    stab,
    file.path(out_root, "s5_to_s10_stability.png")
  )
  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf("[s5->s10 stability] common_events=%d (%.1fs)\n", stab$n_common_events[1L], elapsed))
  print(stab[, c("solution", "kendall_tau_b", "mean_abs_norm_shift", "max_abs_norm_shift")], row.names = FALSE)

  resolution <- build_resolution_summary(
    res_list[["5sections"]],
    res_list[["10sections"]]
  )
  write_table(resolution, file.path(out_root, "resolution_comparison.csv"))
  plot_resolution_comparison(
    resolution,
    file.path(out_root, "resolution_comparison.png")
  )
  cat("[resolution comparison] -> resolution_comparison.csv/png\n")

  runtime <- build_runtime_summary(
    res_list[["5sections"]],
    res_list[["10sections"]]
  )
  write_table(runtime, file.path(out_root, "runtime_efficiency.csv"))
  plot_runtime_efficiency(
    runtime,
    file.path(out_root, "runtime_efficiency.png")
  )
  cat("[runtime efficiency] -> runtime_efficiency.csv/png\n")
}
