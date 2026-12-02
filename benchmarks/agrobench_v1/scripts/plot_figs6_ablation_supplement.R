#!/usr/bin/env Rscript
# Fig. S6: Controlled ablation ladders, white-box arbitration channels, and per-case runtime distributions

suppressPackageStartupMessages({
  library(ggplot2)
  library(cowplot)
  library(grid)
  library(scales)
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
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS6_ablation_tiers_supplement")

P <- PAL_UNIFIED

theme_s6 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.012,
                     left_pt = PANEL_MARGIN_PT[["l"]], right_pt = PANEL_MARGIN_PT[["r"]],
                     bot_pt = PANEL_MARGIN_PT[["b"]]) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.title.position  = "plot",
      plot.tag.position    = c(tag_x, 0.995),
      plot.tag             = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
      plot.title           = element_text(family = "Arial", face = "bold", size = 8.0,
                                          colour = "#111111", hjust = 0,
                                          margin = margin(t = 0, l = 16.0, b = 2.0, unit = "pt")),
      axis.title.x         = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.title.y         = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.text.x          = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      axis.text.y          = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      legend.text          = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111"),
      legend.title         = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111"),
      legend.location      = "plot",
      legend.key.spacing.x = unit(6.0, "pt"),
      plot.margin          = margin(t = 4.5, r = right_pt, b = bot_pt, l = left_pt, unit = "pt")
    )
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: Six-step 3D pose ablation ladder
# ==============================================================================
df_a_raw <- read.csv(file.path(src_dir, "fig6_a_pose_ablation.csv"), stringsAsFactors = FALSE)
df_a_raw <- df_a_raw[order(df_a_raw$order), ]
lvl_a <- df_a_raw$variant_short

df_a <- rbind(
  data.frame(
    order = df_a_raw$order,
    variant = factor(df_a_raw$variant_short, levels = lvl_a),
    dataset = "PB-Unseen-160 (n = 160)",
    hit_pct = df_a_raw$pb160_hit_pct,
    ci_lo   = df_a_raw$pb160_ci_lo,
    ci_hi   = df_a_raw$pb160_ci_hi,
    stringsAsFactors = FALSE
  ),
  data.frame(
    order = df_a_raw$order,
    variant = factor(df_a_raw$variant_short, levels = lvl_a),
    dataset = "AgroBench-Pose (n = 82)",
    hit_pct = df_a_raw$agro82_hit_pct,
    ci_lo   = df_a_raw$agro82_ci_lo,
    ci_hi   = df_a_raw$agro82_ci_hi,
    stringsAsFactors = FALSE
  )
)
df_a$dataset_f <- factor(df_a$dataset, levels = c("AgroBench-Pose (n = 82)", "PB-Unseen-160 (n = 160)"))
df_a$txt_lbl <- ifelse(
  df_a$order == 4 & df_a$dataset == "PB-Unseen-160 (n = 160)",
  sprintf("%.1f%% (PB 90.0%%)", df_a$hit_pct),
  ifelse(df_a$order == 4 & df_a$dataset == "AgroBench-Pose (n = 82)",
         sprintf("%.1f%% (PB 89.0%%)", df_a$hit_pct),
         sprintf("%.1f%%", df_a$hit_pct))
)

pd_a <- position_dodge(width = 0.64)

p_a <- ggplot(df_a, aes(x = hit_pct, y = variant, colour = dataset_f, fill = dataset_f)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 3.55, ymax = 4.45, fill = "#FAF0F0", colour = NA) +
  geom_col(position = pd_a, width = 0.56, alpha = 0.22, colour = NA) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), position = pd_a,
                width = 0.18, linewidth = 0.42, orientation = "y") +
  geom_point(position = pd_a, size = 1.9, stroke = 0) +
  geom_text(data = df_a[df_a$order != 4, ],
            aes(x = ci_hi + 1.8, label = txt_lbl),
            position = pd_a, hjust = 0, vjust = 0.5, show.legend = FALSE,
            family = "Arial", fontface = "plain", size = pt(6.5)) +
  geom_text(data = df_a[df_a$order == 4, ],
            aes(x = ci_hi + 1.8, label = txt_lbl),
            position = pd_a, hjust = 0, vjust = 0.5, show.legend = FALSE,
            colour = P$red_alert,
            family = "Arial", fontface = "plain", size = pt(6.5)) +
  annotate("text", x = 3.0, y = 6.56, hjust = 0, vjust = 0.5,
           label = "'Pro vs. Std (PB-160): '*italic('P')*' = 0.022'", parse = TRUE,
           family = "Arial", size = pt(6.5), colour = P$blue_dark) +
  scale_colour_manual(values = c("PB-Unseen-160 (n = 160)" = P$blue_dark,
                                 "AgroBench-Pose (n = 82)" = P$amber_dark),
                      breaks = c("PB-Unseen-160 (n = 160)", "AgroBench-Pose (n = 82)"),
                      labels = c(expression(paste("PB-Unseen-160 (", italic("n"), " = 160)")),
                                 expression(paste("AgroBench-Pose (", italic("n"), " = 82)"))),
                      name = NULL) +
  scale_fill_manual(values = c("PB-Unseen-160 (n = 160)" = P$blue_dark,
                               "AgroBench-Pose (n = 82)" = P$amber_dark),
                    breaks = c("PB-Unseen-160 (n = 160)", "AgroBench-Pose (n = 82)"),
                    labels = c(expression(paste("PB-Unseen-160 (", italic("n"), " = 160)")),
                               expression(paste("AgroBench-Pose (", italic("n"), " = 82)"))),
                    name = NULL) +
  scale_x_continuous(limits = c(0, 134), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 0.78))) +
  labs(tag = "a",
       title = expression(paste(bold("3D pose ablation ladder ("), bolditalic("n"), bold(" = 242)"))),
       x = "Top-1 hit rate (%, 95% CI)", y = NULL) +
  theme_s6(grid_x = TRUE, tag_x = 0.012, right_pt = 5.5, bot_pt = 4.0) +
  theme(
    legend.position   = "bottom",
    legend.key.size   = unit(5.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1))

# ==============================================================================
# Panel b: Leave-one-out feature ablation on AgroBench-Mut
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "fig6_b_mut_ablation.csv"), stringsAsFactors = FALSE)
df_b <- df_b[order(df_b$order), ]
short_mut_map <- c(
  "openmm_mmgbsa"         = "In-place MM/GBSA",
  "abl_no_boltz2_aff"     = "w/o ipTM Cofold",
  "abl_no_cnn"            = "w/o GNINA 3D-CNN",
  "abl_no_vinardo"        = "w/o Vinardo",
  "abl_no_catalytic_axis" = "Binding Axis Only",
  "agrodock"              = "AgroDock-Pro (Full)",
  "abl_no_mmgbsa"         = "Standard (w/o MM/GBSA)"
)
df_b$y_lbl <- unname(short_mut_map[df_b$variant_key])
df_b$variant_f <- factor(df_b$y_lbl, levels = df_b$y_lbl)
df_b$col_hex <- ifelse(df_b$group_tag == "baseline", P$red_alert,
                ifelse(df_b$group_tag == "standard_opt", P$amber_dark,
                ifelse(df_b$group_tag == "pro", P$blue_dark, P$blue_mid)))

df_b$lbl_expr <- sapply(seq_len(nrow(df_b)), function(i) {
  pv <- df_b$p_vs_pro[i]
  au <- sprintf("%.3f", df_b$test164_auc[i])
  if (is.na(pv)) {
    sprintf("'%s (Ref)'", au)
  } else if (pv < 0.001) {
    sprintf("'%s ('*italic('P')*' < 0.001)'", au)
  } else {
    sprintf("'%s ('*italic('P')*' = %.2f)'", au, pv)
  }
})

p_b <- ggplot(df_b, aes(y = variant_f)) +
  geom_vline(xintercept = 0.50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.36) +
  geom_vline(xintercept = 0.692, colour = P$blue_pale, linetype = "dotted", linewidth = 0.48) +
  geom_errorbar(aes(xmin = test164_ci_lo, xmax = test164_ci_hi, colour = col_hex),
                width = 0.22, linewidth = 0.48, orientation = "y") +
  geom_point(aes(x = test164_auc, colour = col_hex), size = 2.0, stroke = 0) +
  geom_point(aes(x = unseen116_auc, shape = "Unseen-116 ROC-AUC"),
             size = 1.8, colour = P$gray_dark, fill = "#FFFFFF", stroke = 0.55) +
  geom_text(aes(x = test164_ci_hi + 0.015, label = lbl_expr, colour = col_hex),
            parse = TRUE, hjust = 0, vjust = 0.5, show.legend = FALSE,
            family = "Arial", size = pt(6.5)) +
  scale_colour_identity() +
  scale_shape_manual(values = c("Unseen-116 ROC-AUC" = 23),
                     labels = c(expression(paste("Open diamond: Unseen-116 (", italic("n"), " = 116)"))),
                     name = NULL) +
  scale_x_continuous(limits = c(0.42, 1.11), breaks = c(0.45, 0.55, 0.65, 0.75, 0.85), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 0.45))) +
  labs(tag = "b",
       title = expression(paste(bold("Resistance leave-one-out ablation ("), bolditalic("n"), bold(" = 164)"))),
       x = "ROC-AUC (95% bootstrap CI)", y = NULL) +
  theme_s6(grid_x = TRUE, tag_x = 0.012, right_pt = 5.5, bot_pt = 4.0) +
  theme(
    legend.position   = "bottom",
    legend.key.size   = unit(5.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  )

# ==============================================================================
# Panel c: Arbitration channel attribution across 242 blind pose cases
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "fig6_c_channels_7grp.csv"), stringsAsFactors = FALSE)
df_c <- df_c[order(df_c$order), ]
df_c$group_f <- factor(df_c$group_label, levels = rev(df_c$group_label))

df_c_long <- rbind(
  data.frame(group_f = df_c$group_f, order = df_c$order,
             seg = ifelse(df_c$tier_family == "Physics-retained",
                          "Hit: Physics-retained", "Hit: High-order rescue"),
             count = df_c$n_hit, stringsAsFactors = FALSE),
  data.frame(group_f = df_c$group_f, order = df_c$order,
             seg = "Miss",
             count = df_c$n_miss, stringsAsFactors = FALSE)
)
df_c_long$seg_f <- factor(df_c_long$seg,
                          levels = c("Miss", "Hit: High-order rescue", "Hit: Physics-retained"))

C_COLS <- c(
  "Hit: Physics-retained"  = P$blue_dark,
  "Hit: High-order rescue" = P$amber_dark,
  "Miss"                   = P$gray_line
)

p_c <- ggplot(df_c_long, aes(x = count, y = group_f, fill = seg_f)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 5.52, ymax = 7.50, fill = "#F2F6FA", colour = NA) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0.45, ymax = 5.52, fill = "#FDF8EE", colour = NA) +
  geom_col(position = position_stack(reverse = TRUE), width = 0.62, colour = NA) +
  geom_text(
    data = df_c,
    aes(x = n_total + 2.2, y = group_f,
        label = sprintf("%d/%d (%.1f%%)", n_hit, n_total, hit_pct)),
    inherit.aes = FALSE, hjust = 0, vjust = 0.5,
    family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111"
  ) +
  annotate("text", x = 199, y = 5.95, hjust = 1, vjust = 0.5,
           label = "Physics-retained: 61.2%\n(113/148 hit, 76.4%)", lineheight = 0.94,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 199, y = 1.60, hjust = 1, vjust = 0.5,
           label = "Arbitration: 38.8%\n(76/94 hit, 80.9%)", lineheight = 0.94,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  scale_fill_manual(values = C_COLS,
                    breaks = c("Hit: Physics-retained", "Hit: High-order rescue", "Miss"),
                    name = NULL) +
  scale_x_continuous(limits = c(0, 205), breaks = c(0, 50, 100, 150, 200), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 0.45))) +
  labs(tag = "c",
       title = expression(paste(bold("White-box arbitration channels ("), bolditalic("n"), bold(" = 242)"))),
       x = "Number of complexes", y = NULL) +
  theme_s6(grid_x = TRUE, tag_x = 0.012, right_pt = 5.5, bot_pt = 4.0) +
  theme(
    legend.position   = "bottom",
    legend.key.size   = unit(5.2, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1))

# ==============================================================================
# Panel d: Per-case runtime distribution across seven groups
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "figs6_d_per_case_runtime.csv"), stringsAsFactors = FALSE)
df_d$group_f <- factor(df_d$group_label, levels = rev(unique(df_d$group_label[order(df_d$group_order)])))
df_d$hw_f <- factor(df_d$hardware, levels = c("CPU PC", "GPU"))

y_d_labels <- c(
  "Mut: Fast (CPU PC, n = 20)"    = expression(paste("Mut: Fast (CPU PC, ", italic("n"), " = 20)")),
  "Mut: Standard (GPU, n = 164)"  = expression(paste("Mut: Standard (GPU, ", italic("n"), " = 164)")),
  "Mut: Pro (GPU, n = 264)"       = expression(paste("Mut: Pro (GPU, ", italic("n"), " = 264)")),
  "Pose: Fast (CPU PC, n = 20)"   = expression(paste("Pose: Fast (CPU PC, ", italic("n"), " = 20)")),
  "Pose: Fast (GPU, n = 242)"     = expression(paste("Pose: Fast (GPU, ", italic("n"), " = 242)")),
  "Pose: Standard (GPU, n = 242)" = expression(paste("Pose: Standard (GPU, ", italic("n"), " = 242)")),
  "Pose: Pro (GPU, n = 242)"      = expression(paste("Pose: Pro (GPU, ", italic("n"), " = 242)"))
)

med_df <- aggregate(wall_s ~ group_f + hardware, data = df_d, FUN = median)
max_df <- aggregate(wall_s ~ group_f, data = df_d, FUN = max)
med_df <- merge(med_df, max_df, by = "group_f", suffixes = c("_med", "_max"))

set.seed(42)
p_d <- ggplot(df_d, aes(x = wall_s, y = group_f, fill = hw_f, colour = hw_f)) +
  geom_jitter(height = 0.14, width = 0, size = 0.65, stroke = 0, alpha = 0.36, show.legend = FALSE) +
  geom_boxplot(width = 0.48, outlier.shape = NA, alpha = 0.30, linewidth = 0.45) +
  geom_text(data = med_df,
            aes(x = wall_s_max * 1.15, y = group_f,
                label = sprintf("med %.1f s", wall_s_med)),
            inherit.aes = FALSE, hjust = 0, vjust = 0.5,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111") +
  scale_fill_manual(values = c("CPU PC" = P$amber_dark, "GPU" = P$blue_dark), name = NULL) +
  scale_colour_manual(values = c("CPU PC" = P$amber_dark, "GPU" = P$blue_dark), name = NULL) +
  scale_x_log10(limits = c(1.5, 36000), breaks = c(3, 10, 30, 100, 1000, 3000),
                labels = c("3", "10", "30", "100", "1k", "3k"), expand = c(0, 0)) +
  scale_y_discrete(labels = y_d_labels, expand = expansion(add = c(0.45, 0.45))) +
  labs(tag = "d",
       title = "Per-case runtime distribution (CPU vs. GPU)",
       x = "Wall time per case (s, log10)", y = NULL) +
  theme_s6(grid_x = TRUE, tag_x = 0.012, right_pt = 6.0, bot_pt = 4.0) +
  theme(
    legend.position      = "bottom",
    legend.key.size      = unit(5.5, "pt"),
    legend.key.spacing.x = unit(8.0, "pt"),
    legend.margin        = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin    = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1), colour = guide_legend(nrow = 1))

# ==============================================================================
# Assemble rows and export (183 x 156 mm, 600 dpi)
# ==============================================================================
row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(1.04, 0.96), align = "h")
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(1.04, 0.96), align = "h")

figs6 <- cowplot::plot_grid(row1, row2, ncol = 1, rel_heights = c(0.98, 1.02))

save_pub(figs6, out_base, w_mm = 183, h_mm = 156, dpi = 600)
