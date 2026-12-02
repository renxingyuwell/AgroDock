#!/usr/bin/env Rscript
# Fig. S1: Supplementary diagnostic analyses of confidence traps, taxonomic skew, and baseline gaps.

suppressPackageStartupMessages({
  library(ggplot2)
  library(cowplot)
  library(jsonlite)
  library(grid)
})

# Resolve paths cleanly for standalone execution
.args <- commandArgs(trailingOnly = FALSE)
.farg <- grep("^--file=", .args, value = TRUE)
SCRIPT_DIR <- if (length(.farg) > 0L) dirname(normalizePath(sub("^--file=", "", .farg[1L]))) else getwd()
BENCH_DIR <- normalizePath(file.path(SCRIPT_DIR, ".."), mustWork = FALSE)
DEFAULT_SRC_DIR <- file.path(BENCH_DIR, "source_data")
DEFAULT_FIG_DIR <- file.path(BENCH_DIR, "figures_out")
DEFAULT_ASSETS_DIR <- Sys.getenv("AGROBENCH_ASSETS_DIR", unset = file.path(BENCH_DIR, "figure_assets"))

source(file.path(SCRIPT_DIR, "publication_theme.R"))

src_dir  <- Sys.getenv("AGROBENCH_SOURCE_DATA_DIR", unset = DEFAULT_SRC_DIR)
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS1_problem_diagnosis_supplement")
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

P <- PAL_UNIFIED
SZ_LABEL <- 6.5

is_true <- function(x) tolower(trimws(as.character(x))) %in% c("true", "1", "t", "yes")

theme_s1 <- function(grid_y = FALSE, grid_x = FALSE) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.015, 0.995),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      strip.text        = element_text(family = "Arial", face = "plain", size = 7.0,
                                       colour = "#111111", margin = margin(t = 0, b = 1.5, unit = "pt")),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = 8.0,
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
    )
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.28))
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

stats <- jsonlite::fromJSON(file.path(src_dir, "fig1_diag_stats.json"))
df_c  <- read.csv(file.path(src_dir, "fig1_diag_c_confidence_trap.csv"), stringsAsFactors = FALSE)

# ==============================================================================
# Panel a: AutoDock Vina score vs. ligand RMSD on PB-120
# ==============================================================================
df_v <- df_c[df_c$engine == "AutoDock Vina" & df_c$cohort == "PB-120", ]
df_v$status <- factor(ifelse(is_true(df_v$hit), "Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"),
                      levels = c("Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"))

p_a <- ggplot(df_v, aes(x = metric_value, y = rmsd_capped, colour = status)) +
  annotate("rect", xmin = -15.5, xmax = -7.0, ymin = 2.0, ymax = 16.4,
           fill = P$red_wash, alpha = 0.40) +
  geom_hline(yintercept = 2.0, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  annotate("segment", x = -7.0, xend = -7.0, y = 0, yend = 16.4,
           linetype = "dashed", colour = P$red_alert, linewidth = 0.4) +
  geom_point(size = 1.55, shape = 16, stroke = 0, alpha = 0.86) +
  annotate("text", x = -15.2, y = 18.1, hjust = 0, vjust = 1, parse = TRUE,
           label = sprintf('paste("Vina PB-120 (", italic("n"), " = %d): %.1f%% misses \u2264 \u22127 kcal/mol (AUROC = %.3f)")',
                           stats$panel_c$vina_n, stats$panel_c$vina_miss_le_neg7_pct,
                           stats$panel_c$vina_score_auroc_hit_vs_miss),
           family = "Arial", size = pt(SZ_LABEL), colour = P$red_alert) +
  scale_colour_manual(values = c("Hit (\u22642 \u00C5)" = P$blue_mid, "Miss (>2 \u00C5)" = P$red_alert)) +
  scale_x_continuous(limits = c(-15.5, -2.5), breaks = c(-15, -12, -9, -6, -3), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 18.6), breaks = c(0, 2, 5, 10, 16),
                     labels = c("0", "2", "5", "10", "\u226516"), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.1))) +
  labs(title = "Physics energy false positives", x = "AutoDock Vina score (kcal/mol)", y = "Ligand RMSD (\u00C5)") +
  theme_s1(grid_y = TRUE) +
  theme(legend.position = "bottom")

# ==============================================================================
# Panel b: Boltz-2 ipTM vs. ligand RMSD on PLINDER-95
# ==============================================================================
df_p <- df_c[df_c$engine == "Boltz-2" & df_c$cohort == "PLINDER-95", ]
df_p$status <- factor(ifelse(is_true(df_p$hit), "Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"),
                      levels = c("Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"))

p_b <- ggplot(df_p, aes(x = metric_value, y = rmsd_capped, colour = status)) +
  annotate("rect", xmin = 0.70, xmax = 1.02, ymin = 2.0, ymax = 16.4,
           fill = P$red_wash, alpha = 0.42) +
  geom_hline(yintercept = 2.0, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  annotate("segment", x = 0.70, xend = 0.70, y = 0, yend = 16.4,
           linetype = "dashed", colour = P$red_alert, linewidth = 0.4) +
  geom_point(size = 1.55, shape = 16, stroke = 0, alpha = 0.86) +
  annotate("text", x = 0.415, y = 18.1, hjust = 0, vjust = 1, parse = TRUE,
           label = sprintf('paste("Boltz-2 PLINDER-95 (", italic("n"), " = %d): %d/%d misses (%.1f%%) at ipTM \u2265 0.7")',
                           stats$panel_c$boltz2_pl95_n,
                           stats$panel_c$boltz2_pl95_miss_high_conf_n,
                           stats$panel_c$boltz2_pl95_miss_n,
                           stats$panel_c$boltz2_pl95_miss_high_conf_pct),
           family = "Arial", size = pt(SZ_LABEL), colour = P$red_alert) +
  scale_colour_manual(values = c("Hit (\u22642 \u00C5)" = P$blue_mid, "Miss (>2 \u00C5)" = P$red_alert)) +
  scale_x_continuous(limits = c(0.40, 1.02), breaks = c(0.4, 0.6, 0.8, 1.0), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 18.6), breaks = c(0, 2, 5, 10, 16),
                     labels = c("0", "2", "5", "10", "\u226516"), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.1))) +
  labs(title = "Low-similarity PLINDER-95 overconfidence", x = "Complex ipTM", y = "Ligand RMSD (\u00C5)") +
  theme_s1(grid_y = TRUE) +
  theme(legend.position = "bottom")

# ==============================================================================
# Panel c: Full 18-species PDB organic-ligand complex counts
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "fig1_diag_d_pdb_taxonomy.csv"), stringsAsFactors = FALSE)
df_d$x_plot <- df_d$pdb_lig_entries + 1
df_d <- df_d[order(df_d$pdb_lig_entries, df_d$scientific_name), ]
df_d$scientific_name <- factor(df_d$scientific_name, levels = df_d$scientific_name)

group4_labels <- c(
  "Human benchmark"        = "Human",
  "Model organism"         = "Model",
  "Crops & Forestry"       = "Crops & forestry",
  "Agro-pathogens & Pests" = "Pathogens & pests"
)
df_d$grp4 <- factor(group4_labels[df_d$group],
                    levels = c("Human", "Model", "Crops & forestry", "Pathogens & pests"))
pal_d <- c(
  "Human"             = P$blue_dark,
  "Model"             = P$gray_mid,
  "Crops & forestry"  = P$amber_dark,
  "Pathogens & pests" = P$red_alert
)

p_c <- ggplot(df_d, aes(x = x_plot, y = scientific_name, colour = grp4)) +
  geom_segment(aes(x = 1, xend = x_plot, y = scientific_name, yend = scientific_name),
               linewidth = 0.65, alpha = 0.85) +
  geom_point(size = 1.75, shape = 16, stroke = 0) +
  geom_text(aes(label = formatC(pdb_lig_entries, format = "d", big.mark = ",")),
            hjust = -0.26, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_colour_manual(values = pal_d) +
  scale_x_log10(limits = c(1, 320000),
                breaks = c(1, 10, 100, 1000, 10000, 100000),
                labels = c("0", "10", "100", "1k", "10k", "100k"),
                expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.0))) +
  labs(title = "Full 18-species PDB organic-ligand census",
       x = "Protein\u2013organic ligand entries", y = NULL) +
  theme_s1(grid_x = TRUE) +
  theme(
    axis.text.y = element_text(family = "Arial", face = "italic", size = 7.0, colour = "#1F2937"),
    legend.position = "bottom",
    legend.location = "plot",
    legend.key.width = unit(7.0, "pt"),
    legend.spacing.x = unit(6.0, "pt")
  )

# ==============================================================================
# Panel d: Apo-16 backbone C-alpha shift vs. rigid-docking collapse
# ==============================================================================
df_e16 <- read.csv(file.path(src_dir, "fig1_diag_e_apo16_collapse.csv"), stringsAsFactors = FALSE)
df_e16$ca_capped <- pmin(df_e16$holo_ca_vs_apo_rmsd, 16.0)
df_e16 <- df_e16[order(df_e16$rigid_apo_rmsd), ]
df_e16$dev_case <- factor(df_e16$dev_case, levels = df_e16$dev_case)

df_e16_long <- rbind(
  data.frame(dev_case = df_e16$dev_case, metric = "Backbone C\u03B1 RMSD",
             val = df_e16$ca_capped, stringsAsFactors = FALSE),
  data.frame(dev_case = df_e16$dev_case, metric = "Rigid GNINA RMSD",
             val = df_e16$rigid_apo_rmsd_capped, stringsAsFactors = FALSE)
)
df_e16_long$metric <- factor(df_e16_long$metric,
                             levels = c("Backbone C\u03B1 RMSD", "Rigid GNINA RMSD"))

p_d <- ggplot(df_e16) +
  geom_vline(xintercept = 2.0, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  geom_segment(aes(x = ca_capped, xend = rigid_apo_rmsd_capped,
                   y = dev_case, yend = dev_case),
               colour = P$gray_line, linewidth = 0.7) +
  geom_point(data = df_e16_long, aes(x = val, y = dev_case, colour = metric),
             size = 1.9, shape = 16, stroke = 0) +
  annotate("text", x = 8.4, y = 3.5, hjust = 0, vjust = 0.5,
           label = sprintf("Median C\u03B1 = %.2f \u00C5\nMedian dock = %.2f \u00C5\nHit rate = %.1f%% (1/16)",
                           stats$panel_e$apo16_median_ca_rmsd,
                           stats$panel_e$apo16_rigid_median_rmsd,
                           stats$panel_e$apo16_rigid_hit_pct),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL),
           colour = P$red_alert, lineheight = 1.08) +
  scale_colour_manual(values = c("Backbone C\u03B1 RMSD" = P$blue_mid,
                                 "Rigid GNINA RMSD" = P$red_alert)) +
  scale_x_continuous(limits = c(0, 17.5), breaks = c(0, 2, 5, 10, 16),
                     labels = c("0", "2", "5", "10", "\u226516"), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.0))) +
  labs(title = "Apo-16 pair-level collapse",
       x = "RMSD (\u00C5)", y = NULL) +
  theme_s1() +
  theme(legend.position = "bottom")

# ==============================================================================
# Panel e: Supplementary cLogP and functional-group prevalence comparison
# ==============================================================================
df_f <- read.csv(file.path(src_dir, "fig1_diag_f_chemical_space.csv"), stringsAsFactors = FALSE)
df_f$grp <- factor(ifelse(df_f$class == "FDA Orange Book drugs", "FDA", "Pest."),
                   levels = c("FDA", "Pest."))

p_e1 <- ggplot(df_f, aes(x = grp, y = cLogP, fill = grp)) +
  geom_violin(colour = NA, alpha = 0.35, width = 0.85, trim = TRUE) +
  geom_boxplot(width = 0.24, outlier.shape = NA, colour = "#1F2937", linewidth = 0.35, alpha = 0.92) +
  annotate("text", x = 1.5, y = 9.05, hjust = 0.5, vjust = 0.5, parse = TRUE,
           label = sprintf('paste(italic("P"), " = %.1e")', stats$panel_f$cLogP$p),
           family = "Arial", size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_fill_manual(values = c("FDA" = P$blue_mid, "Pest." = P$amber_dark), guide = "none") +
  coord_cartesian(ylim = c(-3.2, 9.8)) +
  scale_y_continuous(breaks = c(-2, 0, 2, 4, 6, 8)) +
  labs(title = "Lipophilicity", x = NULL, y = "cLogP") +
  theme_s1(grid_y = TRUE)

df_bin <- data.frame(
  feat = factor(rep(c("HBD \u2264 1", "Halogen", "Chiral"), each = 2),
                levels = c("HBD \u2264 1", "Halogen", "Chiral")),
  grp  = factor(rep(c("FDA drugs (1,686)", "Pesticides (990)"), 3),
                levels = c("FDA drugs (1,686)", "Pesticides (990)")),
  pct  = c(stats$panel_f$HBD_le1_pct$drug_pct, stats$panel_f$HBD_le1_pct$agro_pct,
           stats$panel_f$halogen_pct$drug_pct, stats$panel_f$halogen_pct$agro_pct,
           stats$panel_f$chiral_pct$drug_pct,  stats$panel_f$chiral_pct$agro_pct)
)

BIN_LABS <- c(
  "FDA drugs (1,686)" = expression(paste("FDA drugs (", italic("n"), " = 1,686)")),
  "Pesticides (990)"  = expression(paste("Pesticides (", italic("n"), " = 990)"))
)

p_e2 <- ggplot(df_bin, aes(x = feat, y = pct, fill = grp)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, colour = NA) +
  geom_text(aes(label = sprintf("%.1f%%", pct)),
            position = position_dodge(width = 0.72), vjust = -0.35,
            family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_fill_manual(values = c("FDA drugs (1,686)" = P$blue_mid, "Pesticides (990)" = P$amber_dark),
                    breaks = names(BIN_LABS), labels = BIN_LABS) +
  scale_y_continuous(limits = c(0, 98), breaks = c(0, 25, 50, 75), expand = c(0, 0)) +
  guides(fill = guide_legend(nrow = 1)) +
  labs(title = "Key structural motifs", x = NULL, y = "Molecules (%)") +
  theme_s1(grid_y = TRUE) +
  theme(legend.position = "bottom")

p_e1 <- p_e1 + labs(tag = "e")
p_e <- cowplot::plot_grid(p_e1, p_e2, nrow = 1, rel_widths = c(0.68, 1.32), align = "h", axis = "tb")

# ==============================================================================
# Panel f: Baseline resistance discrimination on the development set (n = 100)
# ==============================================================================
df_g <- read.csv(file.path(src_dir, "fig1_diag_g_mut_dev100.csv"), stringsAsFactors = FALSE)
short_g <- c(
  "Standalone GNINA (CNNaffinity)" = "GNINA (CNNaff)",
  "OpenMM MM/GBSA (In-place)"      = "MM/GBSA (in-place)",
  "InterFormer (v0.2_affinity)"    = "InterFormer (aff)",
  "Standalone GNINA (CNNscore)"    = "GNINA (CNNscore)",
  "Boltz-2 Affinity Head"          = "Boltz-2 (affinity)",
  "ESM-2 650M (-\u0394logP)"       = "ESM-2 (\u2212\u0394logP)",
  "AutoDock Vina (redock)"         = "Vina (redock)",
  "Standalone GNINA (Vinardo)"     = "GNINA (Vinardo)",
  "AutoDock Vina (score-only)"     = "Vina (score-only)"
)
df_g$short_lbl <- ifelse(df_g$method_label %in% names(short_g),
                         short_g[df_g$method_label], df_g$method_label)
df_g <- df_g[order(df_g$roc_auc), ]
df_g$short_lbl <- factor(df_g$short_lbl, levels = df_g$short_lbl)
df_g$req <- factor(ifelse(is_true(df_g$requires_crystal_pose),
                          "Requires holo crystal", "No crystal required"),
                   levels = c("No crystal required", "Requires holo crystal"))

p_f <- ggplot(df_g, aes(x = roc_auc, y = short_lbl, colour = req)) +
  geom_vline(xintercept = 0.50, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  geom_errorbar(aes(xmin = ci95_low, xmax = ci95_high), orientation = "y",
                width = 0.25, linewidth = 0.52) +
  geom_point(size = 1.95, shape = 16, stroke = 0) +
  geom_text(aes(x = ci95_high, label = sprintf("%.3f", roc_auc)),
            hjust = -0.18, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_colour_manual(values = c("No crystal required" = P$blue_mid,
                                 "Requires holo crystal" = P$amber_dark)) +
  scale_x_continuous(limits = c(0.32, 0.94), breaks = c(0.4, 0.5, 0.6, 0.7, 0.8), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.0))) +
  labs(title = "Mut-100 mutation discrimination", x = "ROC-AUC (95% CI)", y = NULL) +
  theme_s1() +
  theme(legend.position = "bottom")

# ==============================================================================
# Assemble 3 x 2 supplementary layout (183 x 212 mm, 600 dpi)
# ==============================================================================
p_a <- p_a + labs(tag = "a")
p_b <- p_b + labs(tag = "b")
p_c <- p_c + labs(tag = "c")
p_d <- p_d + labs(tag = "d")
p_f <- p_f + labs(tag = "f")

row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(1.0, 1.0), align = "h", axis = "tb")
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(1.08, 0.92), align = "h", axis = "tb")
row3 <- cowplot::plot_grid(p_e, p_f, nrow = 1, rel_widths = c(1.00, 1.00))

figs1 <- cowplot::plot_grid(row1, row2, row3, ncol = 1, rel_heights = c(0.86, 1.24, 0.96))

save_pub(figs1, out_base, w_mm = 183, h_mm = 224, dpi = 600)
message("Saved Fig. S1 -> ", out_base)
