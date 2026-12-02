#!/usr/bin/env Rscript
# Fig. 1: Diagnostic breakdown of single-engine docking failures and agricultural domain gaps.

suppressPackageStartupMessages({
  library(ggplot2)
  library(cowplot)
  library(jsonlite)
  library(grid)
})

.args <- commandArgs(trailingOnly = FALSE)
.farg <- grep("^--file=", .args, value = TRUE)
SCRIPT_DIR <- if (length(.farg) > 0L) dirname(normalizePath(sub("^--file=", "", .farg[1L]))) else getwd()
BENCH_DIR <- normalizePath(file.path(SCRIPT_DIR, ".."), mustWork = FALSE)
DEFAULT_SRC_DIR <- file.path(BENCH_DIR, "source_data")
DEFAULT_FIG_DIR <- file.path(BENCH_DIR, "figures_out")

source(file.path(SCRIPT_DIR, "publication_theme.R"))

src_dir  <- Sys.getenv("AGROBENCH_SOURCE_DATA_DIR", unset = DEFAULT_SRC_DIR)
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig1_problem_diagnosis")

P <- PAL_UNIFIED
SZ_TITLE <- 8.0
SZ_LABEL <- 6.5

is_true <- function(x) tolower(trimws(as.character(x))) %in% c("true", "1", "t", "yes")

theme_fig1 <- function(grid_y = FALSE, grid_x = FALSE) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.015, 0.995),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      strip.text        = element_text(family = "Arial", face = "plain", size = 7.0,
                                       colour = "#111111", margin = margin(t = 0, b = 1.5, unit = "pt")),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
    )
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.28))
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

stats <- jsonlite::fromJSON(file.path(src_dir, "fig1_diag_stats.json"))

# Panel a: PB-120 vs PLINDER-78 failure anatomy
df_a <- read.csv(file.path(src_dir, "fig1_diag_a_failure_anatomy.csv"), stringsAsFactors = FALSE)
df_a <- df_a[!grepl("prior", df_a$cohort, ignore.case = TRUE), ]

method_map <- c(
  "vina"        = "Vina",
  "st_gnina"    = "GNINA",
  "boltz2"      = "Boltz-2",
  "diffdock"    = "DiffDock",
  "interformer" = "InterFormer"
)
df_a$method_short <- factor(method_map[df_a$method],
                            levels = rev(c("Vina", "GNINA", "Boltz-2", "DiffDock", "InterFormer")))
df_a$cohort_label <- factor(
  ifelse(grepl("pb", df_a$cohort, ignore.case = TRUE), "PB-120", "PLINDER-78"),
  levels = c("PB-120", "PLINDER-78")
)

outcome_levels <- c(
  "Hit (RMSD<=2A & PB)",
  "Wrong pose (PB-valid)",
  "PB-invalid (RMSD<=2A)",
  "Wrong pose & PB-invalid",
  "Empty / Failed"
)
outcome_labels <- c(
  "Hit (RMSD<=2A & PB)"     = "Hit (\u22642 \u00C5)",
  "Wrong pose (PB-valid)"   = "Wrong pose",
  "PB-invalid (RMSD<=2A)"   = "PB-invalid",
  "Wrong pose & PB-invalid" = "Wrong & invalid",
  "Empty / Failed"          = "Failed"
)
df_a$outcome <- factor(df_a$outcome, levels = rev(outcome_levels))

pal_a <- c(
  "Hit (RMSD<=2A & PB)"     = P$blue_mid,
  "Wrong pose (PB-valid)"   = P$blue_pale,
  "PB-invalid (RMSD<=2A)"   = P$amber_pale,
  "Wrong pose & PB-invalid" = P$amber_dark,
  "Empty / Failed"          = P$red_alert
)

p_a_hits <- df_a[df_a$outcome == "Hit (RMSD<=2A & PB)" & df_a$pct >= 15, ]

p_a <- ggplot(df_a, aes(x = pct, y = method_short, fill = outcome)) +
  geom_col(width = 0.66, colour = NA) +
  geom_text(data = p_a_hits,
            aes(x = pmax(pct * 0.5, 11), y = method_short, label = sprintf("%.0f%%", pct)),
            inherit.aes = FALSE, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#FFFFFF") +
  facet_wrap(~ cohort_label, nrow = 1) +
  scale_fill_manual(values = pal_a, labels = outcome_labels, breaks = outcome_levels) +
  scale_x_continuous(limits = c(0, 102), breaks = c(0, 50, 100), expand = c(0, 0)) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  labs(title = "Benchmark failure anatomy", x = "Share of complexes (%)", y = NULL) +
  theme_fig1() +
  theme(
    legend.position = "bottom",
    legend.location = "plot",
    panel.spacing   = unit(9, "pt")
  )

# Panel b: Prior-215 orthogonal complementarity vs naive cascade
df_b <- read.csv(file.path(src_dir, "fig1_diag_b_complementarity.csv"), stringsAsFactors = FALSE)
keep_b <- c(
  "Oracle Union (4 engines)",
  "Naive Cofold Cascade",
  "Boltz-2 only (Physics fails)",
  "Both Physics & Boltz-2",
  "Physics only (Boltz-2 fails)"
)
df_b <- df_b[df_b$label %in% keep_b, ]
b_map <- c(
  "Oracle Union (4 engines)"     = "Oracle union",
  "Naive Cofold Cascade"         = "Naive cascade",
  "Boltz-2 only (Physics fails)" = "Boltz-2 only",
  "Both Physics & Boltz-2"       = "Both hit",
  "Physics only (Boltz-2 fails)" = "Physics only"
)
df_b$short_lbl <- factor(b_map[df_b$label],
                         levels = rev(c("Oracle union", "Naive cascade",
                                        "Boltz-2 only", "Both hit", "Physics only")))
pal_b <- c(
  "Oracle union"  = P$blue_dark,
  "Naive cascade" = P$gray_mid,
  "Boltz-2 only"  = P$blue_mid,
  "Both hit"      = P$blue_pale,
  "Physics only"  = P$amber_dark
)

p_b <- ggplot(df_b, aes(x = pct, y = short_lbl, fill = short_lbl)) +
  geom_hline(yintercept = 3.5, linetype = "dashed", colour = P$gray_line, linewidth = 0.4) +
  geom_col(width = 0.62, colour = NA) +
  geom_text(aes(label = sprintf("%.1f%% (%d)", pct, count)),
            hjust = -0.08, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  annotate("text", x = 3.0, y = 4.0, hjust = 0, vjust = 0.5,
           label = sprintf("\u2212%d hits lost", stats$panel_ab$naive_cascade_overwrote_gnina_n),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = "#FFFFFF") +
  annotate("text", x = 1.5, y = 5.58, hjust = 0, vjust = 1,
           label = sprintf("%.1f%% exclusive (%d/215)",
                           stats$panel_ab$exclusive_disagreement_pct,
                           stats$panel_ab$exclusive_disagreement_n),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = P$blue_dark) +
  scale_fill_manual(values = pal_b, guide = "none") +
  scale_x_continuous(limits = c(0, 126), breaks = c(0, 25, 50, 75), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 0.78))) +
  labs(x = "PB+PLINDER hit rate (%)", y = NULL) +
  theme_fig1()

# Panel c: PB-120 Boltz-2 confidence-trap scatter
df_c <- read.csv(file.path(src_dir, "fig1_diag_c_confidence_trap.csv"), stringsAsFactors = FALSE)
df_c_bz <- df_c[df_c$engine == "Boltz-2" & df_c$cohort == "PB-120", ]
df_c_bz$status <- factor(ifelse(is_true(df_c_bz$hit), "Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"),
                         levels = c("Hit (\u22642 \u00C5)", "Miss (>2 \u00C5)"))

p_c <- ggplot(df_c_bz, aes(x = metric_value, y = rmsd_capped, colour = status)) +
  annotate("rect", xmin = 0.70, xmax = 1.02, ymin = 2.0, ymax = 16.4,
           fill = P$red_wash, alpha = 0.42) +
  geom_hline(yintercept = 2.0, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  geom_vline(xintercept = 0.70, linetype = "dashed", colour = P$red_alert, linewidth = 0.4) +
  geom_point(size = 1.45, shape = 16, stroke = 0, alpha = 0.86) +
  annotate("label", x = 0.392, y = 15.9, hjust = 0, vjust = 1,
           fill = alpha("#FFFFFF", 0.90), linewidth = 0, label.padding = unit(0.14, "lines"),
           label = sprintf("Boltz-2 PB-120 (n = %d)\n%d/%d misses (%.1f%%)\nwith ipTM \u2265 0.7",
                           stats$panel_c$boltz2_pb120_n,
                           stats$panel_c$boltz2_pb120_miss_high_conf_n,
                           stats$panel_c$boltz2_pb120_miss_n,
                           stats$panel_c$boltz2_pb120_miss_high_conf_pct),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL),
           colour = P$red_alert, lineheight = 1.06) +
  annotate("text", x = 0.99, y = 2.45, hjust = 1, vjust = 0,
           label = sprintf("Median miss ipTM = %.3f", stats$panel_c$boltz2_pb120_miss_med_iptm),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_colour_manual(values = c("Hit (\u22642 \u00C5)" = P$blue_mid,
                                 "Miss (>2 \u00C5)" = P$red_alert)) +
  scale_x_continuous(limits = c(0.38, 1.02), breaks = c(0.4, 0.6, 0.8, 1.0), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 17.0), breaks = c(0, 2, 5, 10, 16),
                     labels = c("0", "2", "5", "10", "\u226516"), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.1))) +
  labs(x = "Complex ipTM", y = "Ligand RMSD (\u00C5)") +
  theme_fig1(grid_y = TRUE) +
  theme(legend.position = "bottom")

# Panel d: PDB organic-ligand taxonomic distribution across 12 species
df_d <- read.csv(file.path(src_dir, "fig1_diag_d_pdb_taxonomy.csv"), stringsAsFactors = FALSE)
rep_species <- c(
  "Homo sapiens", "Saccharomyces cerevisiae", "Arabidopsis thaliana", "Drosophila melanogaster",
  "Zea mays", "Oryza sativa", "Triticum aestivum", "Populus spp.",
  "Spodoptera frugiperda", "Fusarium graminearum", "Magnaporthe oryzae", "Botrytis cinerea"
)
df_d <- df_d[df_d$scientific_name %in% rep_species, ]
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

p_d <- ggplot(df_d, aes(x = x_plot, y = scientific_name, colour = grp4)) +
  geom_segment(aes(x = 1, xend = x_plot, y = scientific_name, yend = scientific_name),
               linewidth = 0.72, alpha = 0.85) +
  geom_point(size = 1.95, shape = 16, stroke = 0) +
  geom_text(aes(label = formatC(pdb_lig_entries, format = "d", big.mark = ",")),
            hjust = -0.18, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  annotate("text", x = 350, y = 3.2, hjust = 0, vjust = 0.5,
           label = "Viridiplantae 3.5%\nInsecta 0.95%\nvs. Human 35.6%",
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL),
           colour = P$red_alert, lineheight = 1.08) +
  scale_colour_manual(values = pal_d) +
  scale_x_log10(limits = c(1, 520000),
                breaks = c(1, 10, 100, 1000, 10000, 100000),
                labels = c("0", "10", "100", "1k", "10k", "100k"),
                expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.0))) +
  labs(title = "PDB organic-ligand taxonomic skew",
       x = "Protein\u2013organic ligand entries", y = NULL) +
  theme_fig1(grid_x = TRUE) +
  theme(
    axis.text.y = element_text(family = "Arial", face = "italic", size = 7.0, colour = "#1F2937"),
    legend.position = "bottom",
    legend.location = "plot",
    legend.spacing.x = unit(3.0, "pt")
  )

# Panel e: FDA Orange Book (1,686) vs EU/USDA pesticides (990) physicochemical divergence
df_f <- read.csv(file.path(src_dir, "fig1_diag_f_chemical_space.csv"), stringsAsFactors = FALSE)
df_f_sum <- read.csv(file.path(src_dir, "fig1_diag_f_chemical_space_summary.csv"), stringsAsFactors = FALSE)

df_f$grp <- factor(
  ifelse(df_f$class == "FDA Orange Book drugs", "FDA drugs (1,686)", "Pesticides (990)"),
  levels = c("FDA drugs (1,686)", "Pesticides (990)")
)

feats_e <- c("MW", "TPSA", "HBD")
feat_labels <- c(
  "MW"   = "MW (Da)",
  "TPSA" = "TPSA (\u00C5\u00B2)",
  "HBD"  = "HBD (count)"
)
df_e_long <- do.call(rbind, lapply(feats_e, function(ft) {
  data.frame(grp = df_f$grp, feature = unname(feat_labels[ft]), val = df_f[[ft]], stringsAsFactors = FALSE)
}))
df_e_long$feature <- factor(df_e_long$feature, levels = unname(feat_labels))

pvals_e <- df_f_sum[df_f_sum$feature %in% feats_e, ]
y_tops  <- c(860, 250, 9.6)[match(pvals_e$feature, feats_e)]
p_lbl_df <- data.frame(
  feature = factor(unname(feat_labels[pvals_e$feature]), levels = unname(feat_labels)),
  y_top   = y_tops,
  p_text  = sprintf("= %.1e", pvals_e$mwu_p),
  stringsAsFactors = FALSE
)

pal_e <- c("FDA drugs (1,686)" = P$blue_mid, "Pesticides (990)" = P$amber_dark)

p_e <- ggplot(df_e_long, aes(x = grp, y = val, fill = grp)) +
  geom_violin(colour = NA, alpha = 0.35, width = 0.85, trim = TRUE) +
  geom_boxplot(width = 0.24, outlier.shape = NA, colour = "#1F2937", linewidth = 0.35, alpha = 0.92) +
  geom_text(data = p_lbl_df, aes(x = 1.02, y = y_top, label = "P"),
            inherit.aes = FALSE, family = "Arial", fontface = "italic",
            size = pt(SZ_LABEL), hjust = 1, colour = "#1F2937") +
  geom_text(data = p_lbl_df, aes(x = 1.06, y = y_top, label = p_text),
            inherit.aes = FALSE, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), hjust = 0, colour = "#1F2937") +
  facet_wrap(~ feature, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = pal_e) +
  scale_x_discrete(labels = c("FDA", "Pest.")) +
  scale_y_continuous(expand = expansion(mult = c(0.04, 0.14))) +
  guides(fill = guide_legend(nrow = 1)) +
  labs(title = "Drug vs. pesticide physicochemical divergence", x = NULL, y = "Property value") +
  theme_fig1(grid_y = TRUE) +
  theme(
    legend.position = "bottom",
    panel.spacing   = unit(5.5, "pt"),
    axis.text.x     = element_text(family = "Arial", face = "plain", size = 7.0)
  )

# Assemble quantitative diagnostic panels (a-e) by row
p_a <- p_a + labs(tag = "a")
p_b <- p_b + labs(tag = "b")
p_c <- p_c + labs(tag = "c")
p_d <- p_d + labs(tag = "d")
p_e <- p_e + labs(tag = "e")

row1 <- cowplot::plot_grid(p_a, p_b, p_c, nrow = 1,
                           rel_widths = c(1.20, 1.00, 0.92), align = "h", axis = "tb")
row2 <- cowplot::plot_grid(p_d, p_e, nrow = 1,
                           rel_widths = c(1.06, 0.94), align = "h", axis = "tb")

fig1 <- cowplot::plot_grid(row1, row2, ncol = 1, rel_heights = c(1.06, 1.06))
save_pub(fig1, out_base, w_mm = 183, h_mm = 145, dpi = 600)
message("Saved Fig. 1 -> ", out_base)
