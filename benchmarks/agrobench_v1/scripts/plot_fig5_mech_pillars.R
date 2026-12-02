#!/usr/bin/env Rscript
# Fig. 5: Quantitative validation across the four AgroBench-Mech mechanistic pillars (n = 68).

suppressPackageStartupMessages({
  library(ggplot2)
  library(cowplot)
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
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig5_agrobench_mech_pillars")

P <- PAL_UNIFIED

theme_f5 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.016,
                     left_pt = PANEL_MARGIN_PT[["l"]], right_pt = PANEL_MARGIN_PT[["r"]],
                     bot_pt = PANEL_MARGIN_PT[["b"]]) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.title.position = "plot",
      plot.tag.position   = c(tag_x, 0.995),
      plot.tag            = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
      plot.title          = element_text(family = "Arial", face = "bold", size = 8.0,
                                         colour = "#111111", hjust = 0,
                                         margin = margin(t = 0, l = 13.0, b = 2.0, unit = "pt")),
      axis.title.x        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.title.y        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.text.x         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      axis.text.y         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      legend.text         = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111"),
      legend.title        = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111"),
      legend.location     = "plot",
      plot.margin         = margin(t = PANEL_MARGIN_PT[["t"]], r = right_pt,
                                   b = bot_pt, l = left_pt, unit = "pt")
    )
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: Five mechanistic metrics across five methods
# ==============================================================================
df_a <- read.csv(file.path(src_dir, "fig5_overview_5methods.csv"), stringsAsFactors = FALSE)
task_levels <- rev(c(
  "m1_sel_auc", "m2_micro_acc", "m2_stereo_acc", "m4_cyp_auc", "m4_gst_auc"
))
task_labels <- c(
  "m1_sel_auc"    = "Mech-1 Selectivity\n(ROC-AUC, 12:6)",
  "m2_micro_acc"  = "Mech-2 pH 7.4 microstate\n(Accuracy, n = 8)",
  "m2_stereo_acc" = "Mech-2 Chiral eutomer\n(Accuracy, n = 10)",
  "m4_cyp_auc"    = "Mech-4 CYP Inh./SoM\n(ROC-AUC, 5:5)",
  "m4_gst_auc"    = "Mech-4 Plant GST gate\n(ROC-AUC, 4:2)"
)
df_a$task_f <- factor(df_a$task_key, levels = task_levels, labels = unname(task_labels[task_levels]))
m_levels_a <- c("AgroDock", "CNNaffinity", "InterFormer", "Vinardo", "Vina")
df_a$method_f <- factor(df_a$method, levels = rev(m_levels_a))

M_COL_A <- c(
  "AgroDock"    = P$blue_dark,
  "CNNaffinity" = P$blue_mid,
  "InterFormer" = P$amber_dark,
  "Vinardo"     = P$blue_pale,
  "Vina"        = P$gray_mid
)

df_a_agro <- df_a[df_a$method == "AgroDock", ]

p_a <- ggplot(df_a, aes(x = value, y = task_f, fill = method_f)) +
  annotate("rect", xmin = 0, xmax = 0.50, ymin = -Inf, ymax = Inf, fill = "#FAF0F0", colour = NA) +
  geom_vline(xintercept = 0.50, colour = P$red_alert, linetype = "dashed", linewidth = 0.40) +
  geom_col(position = position_dodge(width = 0.78), width = 0.68, colour = NA) +
  geom_text(
    data = df_a_agro,
    aes(x = value + 0.018, y = task_f, label = sprintf("%.2f", value)),
    position = position_nudge(y = 0.31),
    inherit.aes = FALSE, hjust = 0, vjust = 0.5,
    family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark
  ) +
  annotate("text", x = 0.515, y = 5.62, hjust = 0, vjust = 0.5,
           label = "Random (0.50)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert) +
  scale_fill_manual(values = M_COL_A, breaks = m_levels_a, name = NULL) +
  scale_x_continuous(limits = c(0, 1.18), breaks = c(0, 0.25, 0.50, 0.75, 1.00), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.55, 0.90))) +
  labs(tag = "a",
       title = expression(paste(bold("Aligned cross-method benchmark ("), bolditalic("n"), bold(" = 52)"))),
       x = "ROC-AUC or accuracy", y = NULL) +
  theme_f5(grid_x = TRUE, tag_x = 0.016, right_pt = 6.0) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.key.height = unit(5.0, "pt"),
    legend.spacing.x = unit(2.2, "pt"),
    legend.margin    = margin(t = 2, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow = TRUE))

# ==============================================================================
# Panel b: Mech-1 cross-species orthologue selectivity (12 positive vs. 6 negative pairs)
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "fig5_m1_selectivity_18.csv"), stringsAsFactors = FALSE)
df_b <- df_b[order(df_b$AgroDock, decreasing = FALSE), ]
df_b$lbl_f <- factor(df_b$label, levels = df_b$label)
df_b$status_f <- factor(df_b$status, levels = c("Target-pref. (hit)", "Non-target ctrl (hit)", "Misclassified"))

M1_COL <- c(
  "Target-pref. (hit)"    = P$blue_dark,
  "Non-target ctrl (hit)" = P$amber_dark,
  "Misclassified"         = P$red_alert
)

p_b <- ggplot(df_b, aes(x = AgroDock, y = lbl_f, colour = status_f)) +
  geom_vline(xintercept = 0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.38) +
  geom_segment(aes(x = 0, xend = AgroDock, y = lbl_f, yend = lbl_f), linewidth = 0.65) +
  geom_point(size = 1.9, stroke = 0) +
  annotate("text", x = 5.30, y = 4.6, hjust = 1, vjust = 0.5,
           label = "ROC-AUC = 0.875\nAcc = 83.3% (15/18)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 1.06) +
  annotate("text", x = 5.30, y = 2.5, hjust = 1, vjust = 0.5, parse = TRUE,
           label = 'paste("Binom. ", italic("P"), " = 0.0038")',
           family = "Arial", size = pt(6.5), colour = "#1F2937") +
  scale_colour_manual(values = M1_COL, name = NULL) +
  scale_x_continuous(limits = c(-2.6, 5.50), breaks = c(-2, 0, 2, 4)) +
  labs(tag = "b",
       title = expression(paste(bold("Mech-1: Cross-species selectivity ("), bolditalic("n"), bold(" = 18)"))),
       x = "AgroDock selectivity margin (kcal/mol)", y = NULL) +
  theme_f5(grid_x = TRUE, tag_x = 0.016, right_pt = 6.0) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(2.5, "pt"),
    legend.margin    = margin(t = 2, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE, override.aes = list(size = 2.0)))

# ==============================================================================
# Panel c: Mech-2 pH 7.4 microstate (n = 8) and stereoselectivity (n = 10) pairs
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "fig5_m2_microstate_stereo_18.csv"), stringsAsFactors = FALSE)
df_c_micro  <- df_c[df_c$subtype == "microstate_protonation", ]
df_c_stereo <- df_c[df_c$subtype == "stereoisomer_pair", ]
df_c_micro  <- df_c_micro[order(df_c_micro$AgroDock), ]
df_c_stereo <- df_c_stereo[order(df_c_stereo$AgroDock), ]
df_c <- rbind(df_c_stereo, df_c_micro)
df_c$lbl_f <- factor(df_c$label, levels = df_c$label)
df_c$status_f <- factor(df_c$status, levels = c("Microstate (hit)", "Chiral eutomer (hit)", "Misclassified"))

M2_COL <- c(
  "Microstate (hit)"     = P$blue_dark,
  "Chiral eutomer (hit)" = P$blue_mid,
  "Misclassified"        = P$red_alert
)

p_c <- ggplot(df_c, aes(x = AgroDock, y = lbl_f, fill = status_f)) +
  geom_vline(xintercept = 0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.38) +
  geom_hline(yintercept = 10.5, colour = P$gray_mid, linetype = "dotted", linewidth = 0.42) +
  geom_col(width = 0.66, colour = NA) +
  annotate("text", x = 4.75, y = 12.6, hjust = 1, vjust = 0.5,
           label = "Microstate:\n8/8 (100%)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 1.02) +
  annotate("text", x = 4.75, y = 11.1, hjust = 1, vjust = 0.5, parse = TRUE,
           label = 'paste(italic("P"), " = 0.0039")',
           family = "Arial", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 4.75, y = 6.3, hjust = 1, vjust = 0.5,
           label = "Chiral eutomer:\n4/10 (40%)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_mid, lineheight = 1.02) +
  annotate("text", x = 4.75, y = 4.3, hjust = 1, vjust = 0.5,
           label = "Baselines: 30-50%",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark) +
  annotate("text", x = 4.75, y = 3.0, hjust = 1, vjust = 0.5,
           label = "(static pocket ceiling)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert) +
  scale_fill_manual(values = M2_COL, name = NULL) +
  scale_x_continuous(limits = c(-2.85, 4.95), breaks = c(-2, -1, 0, 1, 2, 3, 4)) +
  labs(tag = "c",
       title = expression(paste(bold("Mech-2: Microstate & chiral pairs ("), bolditalic("n"), bold(" = 18)"))),
       x = "Active vs control state margin", y = NULL) +
  theme_f5(grid_x = TRUE, tag_x = 0.016, right_pt = 6.0) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(2.5, "pt"),
    legend.margin    = margin(t = 2, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1))

# ==============================================================================
# Panel d: Mech-3 2D near-attack conformation phase space across esterase families
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "fig5_m3_covalent_nac_16.csv"), stringsAsFactors = FALSE)
df_d$is_cov <- df_d$expected_covalent == "True"
set.seed(42)
df_d$x_plot <- ifelse(df_d$is_cov, df_d$agro_best_d_A, 11.4 + runif(nrow(df_d), -0.35, 0.35))
df_d$y_plot <- ifelse(df_d$is_cov, df_d$agro_best_angle_deg, 53.0 + runif(nrow(df_d), -7.0, 7.0))
df_d$grp_short <- ifelse(df_d$is_cov, "Cov. (10)", "Ctrl (6)")
df_d$grp_f <- factor(df_d$grp_short, levels = c("Cov. (10)", "Ctrl (6)"))
df_d$fam_f <- factor(df_d$enzyme_family, levels = c("AChE", "JHE", "Est-6"))

cov_d <- df_d[df_d$is_cov, ]
d_rng_lbl <- sprintf("NAC zone\n(%.1f-%.1f \u00C5)", min(cov_d$agro_best_d_A), max(cov_d$agro_best_d_A))
ang_rng_lbl <- sprintf("Catalytic Ser NAC (\u22644.2 \u00C5)\n10/10 triad Ser, %.0f-%.0f\u00B0",
                       min(cov_d$agro_best_angle_deg), max(cov_d$agro_best_angle_deg))

p_d <- ggplot(df_d, aes(x = x_plot, y = y_plot, colour = grp_f, shape = fam_f)) +
  annotate("rect", xmin = 1.6, xmax = 4.2, ymin = 65, ymax = 180, fill = "#EEF4FA", colour = NA) +
  geom_vline(xintercept = 4.2, colour = P$red_alert, linetype = "dashed", linewidth = 0.42) +
  geom_hline(yintercept = 65, colour = P$blue_dark, linetype = "dashed", linewidth = 0.35) +
  geom_vline(xintercept = 10.4, colour = P$gray_line, linewidth = 0.35) +
  geom_point(size = 2.25, stroke = 0, alpha = 0.92) +
  annotate("text", x = 3.05, y = 112, hjust = 0.5, vjust = 0.5,
           label = d_rng_lbl,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 0.95) +
  annotate("text", x = 4.45, y = 173, hjust = 0, vjust = 1,
           label = ang_rng_lbl,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 1.06) +
  annotate("text", x = 4.45, y = 145, hjust = 0, vjust = 1,
           label = "Sens/Spec: 100% (16/16)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 4.45, y = 131, hjust = 0, vjust = 1, parse = TRUE,
           label = 'paste("Fisher ", italic("P"), " = 1.2e-4")',
           family = "Arial", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 4.45, y = 113, hjust = 0, vjust = 1,
           label = "Non-cov scores invert\n(AUC 0.20-0.40)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert, lineheight = 1.05) +
  scale_colour_manual(values = c("Cov. (10)" = P$blue_dark, "Ctrl (6)" = P$amber_dark), name = NULL) +
  scale_shape_manual(values = c("AChE" = 16, "JHE" = 17, "Est-6" = 15), name = NULL) +
  scale_x_continuous(limits = c(1.6, 12.4), breaks = c(2, 4, 6, 8, 11.4),
                     labels = c("2", "4", "6", "8", "\u226512"), expand = c(0, 0)) +
  scale_y_continuous(limits = c(40, 185), breaks = c(60, 90, 120, 150, 180)) +
  labs(tag = "d",
       title = expression(paste(bold("Mech-3: Catalytic Ser NAC geometry ("), bolditalic("n"), bold(" = 16)"))),
       x = "Catalytic Ser-electrophile distance (\u00C5)", y = "Attack angle (deg)") +
  theme_f5(grid_x = TRUE, grid_y = TRUE, tag_x = 0.016, left_pt = 6.0) +
  theme(
    legend.position   = "bottom",
    legend.key.width  = unit(7.0, "pt"),
    legend.spacing.x  = unit(4.0, "pt"),
    legend.text       = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111",
                                     margin = margin(r = 3.5, unit = "pt")),
    legend.box.spacing = unit(3.0, "pt"),
    legend.margin     = margin(t = 2, b = 0, unit = "pt"),
    legend.box        = "horizontal"
  ) +
  guides(colour = guide_legend(order = 1, nrow = 1), shape = guide_legend(order = 2, nrow = 1))

# ==============================================================================
# Panel e: Mech-4 CYP450 coordination vs. plant GST selectivity gating
# ==============================================================================
df_e <- read.csv(file.path(src_dir, "fig5_m4_metabolic_16.csv"), stringsAsFactors = FALSE)

df_e_cyp <- df_e[df_e$subgroup == "CYP450", ]
df_e_cyp <- df_e_cyp[order(df_e_cyp$AgroDock), ]
df_e_cyp$lbl_f <- factor(df_e_cyp$label, levels = df_e_cyp$label)
df_e_cyp$cat_s <- ifelse(df_e_cyp$expected_is_inhibitor == "True", "CYP inh. (5/5)", "CYP SoM (5/5)")
df_e_cyp$cat_f <- factor(df_e_cyp$cat_s, levels = c("CYP inh. (5/5)", "CYP SoM (5/5)"))

p_e_cyp <- ggplot(df_e_cyp, aes(x = AgroDock, y = lbl_f, colour = cat_f)) +
  geom_vline(xintercept = 0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.38) +
  geom_segment(aes(x = 0, xend = AgroDock, y = lbl_f, yend = lbl_f), linewidth = 0.65) +
  geom_point(size = 1.85, stroke = 0) +
  annotate("text", x = 3.65, y = 3.7, hjust = 1, vjust = 0.5,
           label = "CYP Acc: 100% (10/10)\nAUC = 1.000",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 1.04) +
  annotate("text", x = 3.65, y = 1.9, hjust = 1, vjust = 0.5, parse = TRUE,
           label = 'paste("Fisher ", italic("P"), " = 0.0040")',
           family = "Arial", size = pt(6.5), colour = P$blue_dark) +
  scale_colour_manual(values = c("CYP inh. (5/5)" = P$amber_dark, "CYP SoM (5/5)" = P$blue_dark), name = NULL) +
  scale_x_continuous(limits = c(-2.6, 3.8), breaks = c(-2, 0, 2, 4)) +
  labs(title = NULL, x = "CYP mechanism score (gate = 0)", y = NULL) +
  theme_f5(grid_x = TRUE, right_pt = 5.0, bot_pt = 2.5) +
  theme(
    plot.margin      = margin(t = 1.0, r = 5.0, b = 3.0, l = 5.5, unit = "pt"),
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(3.0, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 1.8)))

df_e_gst <- df_e[df_e$subgroup == "Plant_GST", ]
df_e_gst <- df_e_gst[order(df_e_gst$AgroDock), ]
df_e_gst$lbl_f <- factor(df_e_gst$label, levels = df_e_gst$label)
df_e_gst$cat_s <- ifelse(df_e_gst$expected_gst_substrate == "True", "GST hit (4/4)", "GST ctrl rej. (2/2)")
df_e_gst$cat_f <- factor(df_e_gst$cat_s, levels = c("GST hit (4/4)", "GST ctrl rej. (2/2)"))

p_e_gst <- ggplot(df_e_gst, aes(x = AgroDock, y = lbl_f, colour = cat_f)) +
  geom_vline(xintercept = 0.50, colour = P$blue_dark, linetype = "dashed", linewidth = 0.38) +
  geom_segment(aes(x = 0.50, xend = AgroDock, y = lbl_f, yend = lbl_f), linewidth = 0.65) +
  geom_point(size = 1.85, stroke = 0) +
  annotate("text", x = 0.03, y = 5.0, hjust = 0, vjust = 0.5,
           label = "GST: 6/6 (100%)\nAUC = 1.000",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_mid, lineheight = 1.02) +
  annotate("text", x = 0.53, y = 1.5, hjust = 0, vjust = 0.5,
           label = "Gate 0.50",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  scale_colour_manual(values = c("GST hit (4/4)" = P$blue_mid, "GST ctrl rej. (2/2)" = P$gray_dark), name = NULL) +
  scale_x_continuous(limits = c(0.0, 0.80), breaks = c(0.0, 0.25, 0.50, 0.75)) +
  labs(title = NULL, x = "GST unclipped confidence (gate = 0.50)", y = NULL) +
  theme_f5(grid_x = TRUE, right_pt = 5.0, bot_pt = 3.5) +
  theme(
    plot.margin      = margin(t = 2.0, r = 5.0, b = 3.5, l = 5.5, unit = "pt"),
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(3.0, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 1.8)))

p_e_hdr <- cowplot::ggdraw() +
  draw_label("e", x = 0.016, y = 0.92, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label(expression(paste(bold("Mech-4: Agro CYP450 & plant GST ("), bolditalic("n"), bold(" = 16)"))),
             x = 0.088, y = 0.88, hjust = 0, vjust = 1,
             fontfamily = "Arial", size = 8.0, colour = "#111111")

p_e_body <- cowplot::plot_grid(p_e_cyp, p_e_gst, ncol = 1, rel_heights = c(0.57, 0.43), align = "v", axis = "lr")
p_e <- cowplot::plot_grid(p_e_hdr, p_e_body, ncol = 1, rel_heights = c(0.065, 0.935))

# ==============================================================================
# Panel f: Overall AgroBench-Mech success rate with 95% confidence intervals
# ==============================================================================
df_f <- read.csv(file.path(src_dir, "fig5_f_summary_ci.csv"), stringsAsFactors = FALSE)
m_order_f <- c("AgroDock", "InterFormer", "CNNaffinity", "Vinardo", "Vina")
df_f$method_f <- factor(df_f$method, levels = rev(m_order_f))
met_lvls <- rev(c("m1_auc", "m2_micro_acc", "m2_stereo_acc", "m4_cyp_auc"))
met_lbls <- c(
  "m1_auc"        = "Mech-1 Selectivity\n(AUC, 12:6)",
  "m2_micro_acc"  = "Mech-2 Microstate\n(Acc, n = 8)",
  "m2_stereo_acc" = "Mech-2 Chiral\n(Acc, n = 10)",
  "m4_cyp_auc"    = "Mech-4 CYP\n(AUC, 5:5)"
)
df_f$met_f <- factor(df_f$metric_key, levels = met_lvls, labels = unname(met_lbls[met_lvls]))

p_f <- ggplot(df_f, aes(x = estimate, y = met_f, colour = method_f, shape = method_f)) +
  annotate("rect", xmin = 0, xmax = 0.50, ymin = -Inf, ymax = Inf, fill = "#FAF0F0", colour = NA) +
  geom_vline(xintercept = 0.50, colour = P$red_alert, linetype = "dashed", linewidth = 0.40) +
  geom_hline(yintercept = c(1.5, 2.5, 3.5), colour = "#ECEFF3", linewidth = 0.35) +
  geom_errorbarh(
    aes(xmin = ci_lo, xmax = ci_hi),
    position = position_dodge(width = 0.78), height = 0.0, linewidth = 0.48
  ) +
  geom_point(
    position = position_dodge(width = 0.78), size = 1.75, stroke = 0
  ) +
  scale_colour_manual(values = M_COL_A, breaks = m_order_f, name = NULL) +
  scale_shape_manual(values = c("AgroDock" = 16, "InterFormer" = 15, "CNNaffinity" = 17, "Vinardo" = 18, "Vina" = 16),
                     breaks = m_order_f, name = NULL) +
  scale_x_continuous(limits = c(0, 1.04), breaks = c(0, 0.25, 0.50, 0.75, 1.00), expand = c(0, 0)) +
  labs(tag = "f",
       title = expression(bold("Effect size & 95% CI across engines")),
       x = "Point estimate (Bootstrap / Wilson 95% CI)", y = NULL) +
  theme_f5(grid_x = TRUE, tag_x = 0.016, left_pt = 6.0, right_pt = 7.0) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(4.5, "pt"),
    legend.spacing.x = unit(2.0, "pt"),
    legend.margin    = margin(t = 2, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# ==============================================================================
# Assemble rows and export (183 x 216 mm, 600 dpi)
# ==============================================================================
row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(0.47, 0.53))
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(0.49, 0.51))
row3 <- cowplot::plot_grid(p_e, p_f, nrow = 1, rel_widths = c(0.50, 0.50))

fig5 <- cowplot::plot_grid(row1, row2, row3, ncol = 1, rel_heights = c(0.90, 0.96, 1.14))
save_pub(fig5, out_base, w_mm = 183, h_mm = 216, dpi = 600)
message("Saved Fig. 5 -> ", out_base)
