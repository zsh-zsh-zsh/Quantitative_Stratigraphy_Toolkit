## Run cross-method comparison, sampling/truth analysis and single-run metrics on the simulated 5-section dataset.

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) < 1L) stop("Run this script with Rscript")
script_path <- normalizePath(sub("^--file=", "", script_arg[1L]), winslash = "/", mustWork = TRUE)
simulation_dir <- dirname(dirname(script_path))
root <- dirname(simulation_dir)

source(file.path(root, "comparison", "src", "comparison_core.R"))
source(file.path(root, "comparison", "src", "comparison_plotting.R"))
source(file.path(simulation_dir, "src", "simulation_truth_core.R"))
source(file.path(simulation_dir, "src", "simulation_truth_plotting.R"))

write_table <- function(df, path) {
  write.csv(df, path, row.names = FALSE, na = "", quote = FALSE)
}

write_json_file <- function(obj, path) {
  jsonlite::write_json(
    obj, path,
    auto_unbox = TRUE,
    pretty = TRUE,
    digits = NA,
    dataframe = "rows",
    na = "null",
    null = "null"
  )
}

sim_dirs <- list(
  CONOP = file.path(simulation_dir, "results", "sim5", "conop_sim5"),
  HORSE = file.path(simulation_dir, "results", "sim5", "horse_sim5"),
  UAM = file.path(simulation_dir, "results", "sim5", "uam_sim5"),
  AEO = file.path(simulation_dir, "results", "sim5", "aeo_sim5"),
  RASC = file.path(simulation_dir, "results", "sim5", "rasc_sim5")
)
missing_dirs <- sim_dirs[!dir.exists(unlist(sim_dirs))]
if (length(missing_dirs)) {
  stop("Missing simulation method output directories: ", paste(unlist(missing_dirs), collapse = ", "))
}

t0 <- proc.time()[["elapsed"]]
inputs <- read_simulation_inputs(simulation_dir)
sampling <- build_sampling_tables(inputs$raw, inputs$truth, inputs$sections)
cat(sprintf(
  "[sim5] raw rows=%d; potential pairs=%d; detected pairs=%d; potential occurrences=%d; sampled=%d\n",
  nrow(inputs$raw), nrow(sampling$local), sum(sampling$local$detected),
  sum(sampling$local$potential_horizons), sum(sampling$local$sampled_horizons)
))

## ---------------------------------------------------------------------------
## Cross-method comparison outputs under simulation/results/sim5_comparison
## ---------------------------------------------------------------------------
res <- compare_run(root, "sim5", dirs = sim_dirs, run_name = "simulation_sim5")
summary <- res$summary
cmp_dir <- file.path(simulation_dir, "results", "sim5_comparison")
cmp_tables <- file.path(cmp_dir, "tables")
cmp_figures <- file.path(cmp_dir, "figures")
dir.create(cmp_tables, recursive = TRUE, showWarnings = FALSE)
dir.create(cmp_figures, recursive = TRUE, showWarnings = FALSE)

write_table(res$metrics_df, file.path(cmp_tables, "method_metrics.csv"))
write_table(res$tau_df, file.path(cmp_tables, "pairwise_kendall_tau.csv"))
write_table(res$event_df, file.path(cmp_tables, "event_scores_all_methods.csv"))
write_table(res$taxon_df, file.path(cmp_tables, "taxon_scores_all_methods.csv"))
write_table(res$top_disagreement_df, file.path(cmp_tables, "top_disagreement_events.csv"))
write_table(res$section_df, file.path(cmp_tables, "section_consistency.csv"))
write_table(res$event_type_df, file.path(cmp_tables, "event_type_summary.csv"))
write_table(res$extremeness_df, file.path(cmp_tables, "method_extremeness.csv"))

label <- "sim5"
plot_tau_matrix(
  res$tau_mat, file.path(cmp_figures, "pairwise_kendall_tau.png"),
  sprintf("Pairwise event-order agreement (simulation sim5, %d events)", summary$n_events)
)
plot_stratigraphic_consistency(
  res$metrics_df, file.path(cmp_figures, "stratigraphic_consistency.png"),
  sprintf("Stratigraphic consistency of six event-score vectors (simulation sim5)")
)
plot_event_rank_spread(
  res$event_df, PRIMARY_SOLUTIONS, file.path(cmp_figures, "event_rank_spread.png"),
  sprintf("Cross-method event-score spread (simulation sim5)")
)
plot_section_consistency_heatmap(
  res$section_df, file.path(cmp_figures, "section_consistency_heatmap.png"),
  "Per-section event-order consistency (simulation sim5)", label
)
plot_disagreement_structure(
  res$event_df, file.path(cmp_figures, "disagreement_structure.png"),
  "Disagreement structure and method extremeness (simulation sim5)", label
)
cat(sprintf(
  "[sim5 comparison] edges=%d local_pairs=%d unanimous=%.3f contested=%.3f (%.1fs)\n",
  summary$n_constraint_edges, res$metrics_df$local_pairs_total[1L],
  summary$consensus$unanimous_strict_fraction, summary$consensus$contested_fraction,
  proc.time()[["elapsed"]] - t0
))

## ---------------------------------------------------------------------------
## Truth / sampling analysis outputs under simulation/results/sim5_truth
## ---------------------------------------------------------------------------
t1 <- proc.time()[["elapsed"]]
ta <- build_truth_analysis(res$data, inputs$truth, sampling$global)
resolution <- build_resolution_single(res)
runtime <- build_runtime_single(res)

truth_dir <- file.path(simulation_dir, "results", "sim5_truth")
truth_tables <- file.path(truth_dir, "tables")
truth_figures <- file.path(truth_dir, "figures")
dir.create(truth_tables, recursive = TRUE, showWarnings = FALSE)
dir.create(truth_figures, recursive = TRUE, showWarnings = FALSE)

write_table(sampling$local, file.path(truth_tables, "sampling_local_ranges.csv"))
write_table(sampling$section_summary, file.path(truth_tables, "sampling_section_summary.csv"))
write_table(sampling$global, file.path(truth_tables, "sampling_global_ranges.csv"))
write_table(ta$event_df, file.path(truth_tables, "method_event_truth.csv"))
write_table(ta$taxon_df, file.path(truth_tables, "method_taxon_truth.csv"))
write_table(ta$summary_df, file.path(truth_tables, "method_truth_summary.csv"))
write_table(ta$consensus_summary, file.path(truth_tables, "consensus_truth_summary.csv"))
write_table(ta$pairwise_by_class, file.path(truth_tables, "method_pairwise_truth_by_consensus.csv"))
write_table(resolution, file.path(cmp_tables, "resolution_simulation.csv"))
write_table(runtime, file.path(cmp_tables, "runtime_simulation.csv"))

plot_simulation_design(
  inputs$sections, inputs$truth, inputs$raw,
  file.path(truth_figures, "simulation_design.png"), inputs$design
)
plot_truth_vs_observed_ranges(
  sampling$global, file.path(truth_figures, "sampling_truth_vs_observed_ranges.png"),
  n_show = 18L
)
plot_sampling_effect_summary(
  sampling, file.path(truth_figures, "sampling_effect_summary.png")
)
plot_method_truth_recovery(
  ta$summary_df, file.path(truth_figures, "method_truth_recovery.png")
)
plot_truth_event_scatter(
  ta$event_df, ta$summary_df, file.path(truth_figures, "event_truth_scatter.png")
)
plot_consensus_truth_accuracy(
  ta$consensus_summary, ta$pairwise_by_class,
  file.path(truth_figures, "consensus_truth_accuracy.png")
)
plot_hardest_range_recovery(
  ta$taxon_df, file.path(truth_figures, "hardest_range_recovery.png"), n_show = 15L
)
plot_resolution_simulation(
  resolution, file.path(cmp_figures, "resolution_simulation.png")
)
plot_runtime_simulation(
  runtime, file.path(cmp_figures, "runtime_simulation.png")
)

summary$files$tables <- c(summary$files$tables, "resolution_simulation.csv", "runtime_simulation.csv")
summary$files$figures <- c(summary$files$figures, "resolution_simulation.png", "runtime_simulation.png")
write_json_file(summary, file.path(cmp_dir, "summary.json"))

loc_det <- sampling$local[sampling$local$detected, , drop = FALSE]
g <- sampling$global
design_summary <- list(
  seed = inputs$design$seed,
  global_time_start = inputs$design$global_time_start,
  global_time_end = inputs$design$global_time_end,
  time_unit = inputs$design$time_unit,
  depth_unit = inputs$design$depth_unit,
  n_species_pool = inputs$design$n_species_pool,
  n_sections_planned = inputs$design$n_sections_planned,
  n_rows_raw = inputs$design$n_rows_raw,
  n_rows_potential = inputs$design$n_rows_potential,
  n_sections_with_occurrences = inputs$design$n_sections_with_occurrences,
  n_species_with_any_occurrence = inputs$design$n_species_with_any_occurrence,
  overall_empirical_detection_rate = inputs$design$overall_empirical_detection_rate,
  section_sampling = inputs$design$section_sampling
)

sampling_summary <- list(
  potential_species_section_pairs = as.integer(nrow(sampling$local)),
  detected_species_section_pairs = as.integer(sum(sampling$local$detected)),
  missed_species_section_pairs = as.integer(sum(!sampling$local$detected)),
  missed_pair_labels = paste(
    sampling$local$section_id[!sampling$local$detected],
    sampling$local$taxon[!sampling$local$detected],
    sep = ": "
  ),
  potential_occurrences = as.integer(sum(sampling$local$potential_horizons)),
  sampled_occurrences = as.integer(sum(sampling$local$sampled_horizons)),
  empirical_detection_rate = sum(sampling$local$sampled_horizons) / sum(sampling$local$potential_horizons),
  local_horizons_with_any_sampled_occurrence = as.integer(length(unique(paste(
    inputs$raw$section_id, inputs$raw$depth_from, sep = "\r"
  )))),
  single_potential_horizon_pairs_total = as.integer(sum(sampling$local$potential_horizons == 1L)),
  single_potential_horizon_pairs_detected = as.integer(sum(
    sampling$local$potential_horizons == 1L & sampling$local$detected
  )),
  section_summary = sampling$section_summary,
  global_range = list(
    base_delay = as.list(quantile_summary(g$base_delay)),
    top_advance = as.list(quantile_summary(g$top_advance)),
    duration_coverage = as.list(quantile_summary(g$duration_coverage)),
    empirical_detection_rate = as.list(quantile_summary(g$empirical_detection_rate)),
    n_potential_sections_total = as.integer(sum(g$n_potential_sections)),
    n_detected_sections_total = as.integer(sum(g$n_detected_sections)),
    n_missed_sections_total = as.integer(sum(g$sections_missed)),
    n_species_with_any_missed_section = as.integer(sum(g$sections_missed > 0)),
    cor_duration_coverage_vs_detectability = cor(g$duration_coverage, g$detectability),
    n_species_duration_coverage_below_0.8 = as.integer(sum(g$duration_coverage < 0.8)),
    n_species_duration_coverage_below_0.7 = as.integer(sum(g$duration_coverage < 0.7))
  ),
  local_range = list(
    base_delay_true = as.list(quantile_summary(loc_det$base_delay_true)),
    top_advance_true = as.list(quantile_summary(loc_det$top_advance_true)),
    base_delay_potential = as.list(quantile_summary(loc_det$base_delay_potential)),
    top_advance_potential = as.list(quantile_summary(loc_det$top_advance_potential)),
    local_coverage_vs_potential = as.list(quantile_summary(loc_det$local_coverage_vs_potential)),
    local_coverage_vs_true = as.list(quantile_summary(loc_det$local_coverage_vs_true)),
    interior_gap_horizons = as.list(quantile_summary(loc_det$interior_gap_horizons)),
    frac_zero_base_delay_potential = mean(loc_det$base_delay_potential == 0),
    frac_zero_top_advance_potential = mean(loc_det$top_advance_potential == 0),
    frac_full_local_coverage_potential = mean(loc_det$local_coverage_vs_potential == 1)
  )
)

truth_summary <- list(
  generated_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
  run_name = "simulation_sim5_truth",
  design = design_summary,
  sampling = sampling_summary,
  truth_recovery = list(
    n_events = as.integer(nrow(ta$event_df)),
    n_taxa = as.integer(length(unique(ta$event_df$taxon))),
    method_truth_summary = ta$summary_df,
    consensus_summary = ta$consensus_summary,
    pairwise_by_class = ta$pairwise_by_class
  ),
  resolution = resolution,
  runtime = runtime,
  files = list(
    tables = c(
      "sampling_local_ranges.csv", "sampling_section_summary.csv",
      "sampling_global_ranges.csv", "method_event_truth.csv",
      "method_taxon_truth.csv", "method_truth_summary.csv",
      "consensus_truth_summary.csv", "method_pairwise_truth_by_consensus.csv"
    ),
    figures = c(
      "simulation_design.png", "sampling_truth_vs_observed_ranges.png",
      "sampling_effect_summary.png", "method_truth_recovery.png",
      "event_truth_scatter.png", "consensus_truth_accuracy.png",
      "hardest_range_recovery.png"
    )
  )
)
write_json_file(truth_summary, file.path(truth_dir, "summary.json"))

cat(sprintf(
  "[sim5 truth/sampling] tables+figures written (%.1fs) -> %s ; %s\n",
  proc.time()[["elapsed"]] - t1, truth_dir, cmp_dir
))
cat("[sim5 truth summary]\n")
print(ta$summary_df[, c(
  "solution", "kendall_tau_b_truth", "kendall_tau_b_fad_truth", "kendall_tau_b_lad_truth",
  "pairwise_correct_rate", "pairwise_wrong_rate", "pairwise_tie_rate",
  "mean_abs_event_err_norm", "mean_range_iou", "median_range_iou"
)], row.names = FALSE, digits = 4)
cat("[sim5 consensus summary]\n")
print(ta$consensus_summary, row.names = FALSE, digits = 4)
cat(sprintf("[sim5 total elapsed] %.1fs\n", proc.time()[["elapsed"]] - t0))
