#!/usr/bin/env Rscript
# Fig. 6: Deployment-oriented tiered simplification and cross-hardware capability evaluation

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
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig6_ablation_tiers_pareto")

P <- PAL_UNIFIED

theme_f6 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.012,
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
      plot.margin          = margin(t = PANEL_MARGIN_PT[["t"]], r = right_pt,
                                    b = bot_pt, l = left_pt, unit = "pt")
    )
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: Deployment tiers across CPU-only, standard GPU, and induced-fit hardware profiles
# ==============================================================================
tiers_meta <- data.frame(
  y      = c(3.0, 2.0, 1.0),
  ymin   = c(2.58, 1.58, 0.58),
  ymax   = c(3.42, 2.42, 1.42),
  fill   = c("#FDF8EE", "#EEF4FA", "#F5F7FA"),
  border = c(P$amber_pale, P$blue_dark, P$gray_line),
  bwd    = c(0.45, 0.72, 0.45),
  name   = c("AgroDock-Fast", "AgroDock-Standard (Default)", "AgroDock-Pro"),
  hw     = c("CPU PC (0 GB VRAM)", "Single GPU (\u2265 12 GB)", "Workstation (\u2265 20 GB)"),
  role   = c("Field & baseline triage", "Mainstream agroforestry R&D", "Hard targets & mechanism"),
  speed  = c("13.9 s pose | 3.8 s mut", "145.6 s pose | 8.4 s mut", "359.1 s pose | 11.6 s mut"),
  stringsAsFactors = FALSE
)

mod_cols <- data.frame(
  x   = c(33.5, 42.5, 51.5, 60.5, 69.5),
  lbl = c("Multi-box\nphysics", "Boltz-2\ncofolding", "ESM-2\ndual-axis", "Protenix /\nDiffDock-L", "Local IFD &\n4 mech. pillars"),
  stringsAsFactors = FALSE
)

mod_states <- data.frame(
  x = rep(mod_cols$x, times = 3),
  y = rep(c(3.0, 2.0, 1.0), each = 5),
  state = c(
    "on",  "off", "off", "off",   "off",
    "on",  "on",  "on",  "off",   "off",
    "on",  "on",  "on",  "gated", "on"
  ),
  stringsAsFactors = FALSE
)

p_a <- ggplot() +
  geom_rect(data = tiers_meta,
            aes(xmin = 0.6, xmax = 99.4, ymin = ymin, ymax = ymax, fill = fill, colour = border, linewidth = bwd)) +
  scale_fill_identity() +
  scale_colour_identity() +
  scale_linewidth_identity() +
  # Header row (7.0 pt / 6.5 pt plain - strict fontface rule)
  annotate("text", x = 2.0, y = 3.82, hjust = 0, vjust = 0.5,
           label = "Deployment tier & hardware", family = "Arial", fontface = "plain", size = pt(7.0), colour = "#111111") +
  geom_text(data = mod_cols, aes(x = x, y = 3.82, label = lbl),
            hjust = 0.5, vjust = 0.5, lineheight = 0.92,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111") +
  annotate("text", x = 75.2, y = 3.82, hjust = 0, vjust = 0.5,
           label = "Target users & median speed", family = "Arial", fontface = "plain", size = pt(7.0), colour = "#111111") +
  geom_segment(data = mod_cols, aes(x = x, xend = x, y = 0.68, yend = 3.35),
               colour = "#E3E7EE", linewidth = 0.30) +
  # Left tier (7.0 pt plain dark blue) & hardware (6.5 pt plain)
  geom_text(data = tiers_meta, aes(x = 2.0, y = y + 0.14, label = name),
            hjust = 0, vjust = 0.5, family = "Arial", fontface = "plain", size = pt(7.0), colour = P$blue_dark) +
  geom_text(data = tiers_meta, aes(x = 2.0, y = y - 0.16, label = hw),
            hjust = 0, vjust = 0.5, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark) +
  # Right role (7.0 pt plain) & speed (6.5 pt plain)
  geom_text(data = tiers_meta, aes(x = 75.2, y = y + 0.14, label = role),
            hjust = 0, vjust = 0.5, family = "Arial", fontface = "plain", size = pt(7.0), colour = "#111111") +
  geom_text(data = tiers_meta, aes(x = 75.2, y = y - 0.16, label = speed),
            hjust = 0, vjust = 0.5, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  # Vector status dots
  geom_point(data = mod_states[mod_states$state == "off", ], aes(x = x, y = y),
             shape = 21, size = 3.1, fill = "#FFFFFF", colour = P$gray_line, stroke = 0.65) +
  geom_point(data = mod_states[mod_states$state == "on", ], aes(x = x, y = y),
             shape = 16, size = 3.3, colour = P$blue_dark, stroke = 0) +
  geom_point(data = mod_states[mod_states$state == "gated", ], aes(x = x, y = y),
             shape = 21, size = 3.3, fill = P$amber_pale, colour = P$amber_dark, stroke = 0.85) +
  geom_point(data = mod_states[mod_states$state == "gated", ], aes(x = x, y = y),
             shape = 16, size = 1.4, colour = P$amber_dark, stroke = 0) +
  annotate("text", x = 60.5, y = 0.72, hjust = 0.5, vjust = 0.5,
           label = "26% gated", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  # Bottom vector legend strip (6.5 pt plain)
  geom_point(aes(x = 27.5, y = 0.25), shape = 16, size = 2.6, colour = P$blue_dark, stroke = 0) +
  annotate("text", x = 29.0, y = 0.25, hjust = 0, vjust = 0.5,
           label = "Active module", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111") +
  geom_point(aes(x = 42.5, y = 0.25), shape = 21, size = 2.6, fill = P$amber_pale, colour = P$amber_dark, stroke = 0.75) +
  geom_point(aes(x = 42.5, y = 0.25), shape = 16, size = 1.0, colour = P$amber_dark, stroke = 0) +
  annotate("text", x = 44.0, y = 0.25, hjust = 0, vjust = 0.5,
           label = "On-demand gated (26% cases)", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111") +
  geom_point(aes(x = 68.0, y = 0.25), shape = 21, size = 2.6, fill = "#FFFFFF", colour = P$gray_line, stroke = 0.65) +
  annotate("text", x = 69.5, y = 0.25, hjust = 0, vjust = 0.5,
           label = "Pruned for accessibility", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  coord_cartesian(xlim = c(0, 100), ylim = c(0.05, 4.18), expand = FALSE) +
  labs(tag = "a", title = "Tiered simplification for diverse agroforestry research labs") +
  theme_void(base_family = "Arial") +
  theme(
    plot.tag.position = c(0.006, 0.995),
    plot.tag          = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
    plot.title        = element_text(family = "Arial", face = "bold", size = 8.0, colour = "#111111", hjust = 0,
                                     margin = margin(t = 0, l = 16.0, b = 3.0, unit = "pt")),
    plot.margin       = margin(t = 4.5, r = 6.0, b = 3.5, l = 6.0, unit = "pt")
  )

# ==============================================================================
# Panel b: 3D pose accuracy vs. per-case runtime across AgroDock tiers
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "fig6_d_pose_pareto.csv"), stringsAsFactors = FALSE)
df_ext <- read.csv(file.path(src_dir, "fig6_d_external_refs.csv"), stringsAsFactors = FALSE)
ext_keep <- df_ext[df_ext$engine_key %in% c("boltz2", "st_gnina", "autodock_vina"), ]

df_b_long <- rbind(
  data.frame(wall_s = df_d$pose_median_wall_s, hit = df_d$comb242_hit_pct,
             tier = df_d$tier_id, series = "Combined (n = 242)", stringsAsFactors = FALSE),
  data.frame(wall_s = df_d$pose_median_wall_s, hit = df_d$pb160_hit_pct,
             tier = df_d$tier_id, series = "PB-Unseen-160", stringsAsFactors = FALSE),
  data.frame(wall_s = df_d$pose_median_wall_s, hit = df_d$agro82_hit_pct,
             tier = df_d$tier_id, series = "AgroBench-Pose", stringsAsFactors = FALSE)
)
df_b_long$series_f <- factor(df_b_long$series,
                             levels = c("Combined (n = 242)", "PB-Unseen-160", "AgroBench-Pose"))

df_b_lbl <- data.frame(
  dx = c(18.5, 128.0, 415.0),
  dy = c(55.4, 83.4, 78.1),
  hj = c(0, 1, 0),
  lbl = c("Fast (CPU)\n13.9 s, 56.2%",
          "Standard (12 GB)\n145.6 s, 74.4%",
          "Pro (20 GB)\n359.1 s, 78.1%"),
  stringsAsFactors = FALSE
)

b_leg_labels <- c(
  expression(paste("Combined (", italic("n"), " = 242)")),
  "PB-Unseen-160",
  "AgroBench-Pose"
)

p_b <- ggplot(df_b_long, aes(x = wall_s, y = hit, colour = series_f, linetype = series_f)) +
  geom_hline(data = ext_keep, aes(yintercept = comb242_hit_pct),
             colour = P$gray_mid, linetype = "dashed", linewidth = 0.34, inherit.aes = FALSE) +
  annotate("text", x = 1120, y = 66.9 + 1.5, hjust = 1, vjust = 0,
           label = "Boltz-2: 66.9%", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  annotate("text", x = 1120, y = 45.5 + 1.5, hjust = 1, vjust = 0,
           label = "GNINA: 45.5%", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  annotate("text", x = 1120, y = 29.3 + 1.5, hjust = 1, vjust = 0,
           label = "Vina: 29.3%", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  geom_segment(aes(x = 13.88, y = 56.2, xend = 18.0, yend = 55.8),
               inherit.aes = FALSE, colour = P$blue_pale, linewidth = 0.35) +
  geom_segment(aes(x = 145.55, y = 74.4, xend = 118.0, yend = 80.0),
               inherit.aes = FALSE, colour = P$blue_pale, linewidth = 0.35) +
  geom_line(linewidth = 0.72) +
  geom_point(aes(shape = series_f), size = 2.1, fill = "#FFFFFF", stroke = 0.65) +
  geom_text(data = df_b_lbl, aes(x = dx, y = dy, label = lbl, hjust = hj),
            inherit.aes = FALSE, vjust = 0.5, lineheight = 0.92,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  scale_colour_manual(values = c("Combined (n = 242)" = P$blue_dark,
                                 "PB-Unseen-160"      = P$blue_mid,
                                 "AgroBench-Pose"     = P$amber_dark),
                      labels = b_leg_labels, name = NULL) +
  scale_linetype_manual(values = c("Combined (n = 242)" = "solid",
                                   "PB-Unseen-160"      = "dotted",
                                   "AgroBench-Pose"     = "dotdash"),
                        labels = b_leg_labels, name = NULL) +
  scale_shape_manual(values = c("Combined (n = 242)" = 16,
                                "PB-Unseen-160"      = 21,
                                "AgroBench-Pose"     = 24),
                     labels = b_leg_labels, name = NULL) +
  scale_x_log10(limits = c(8.0, 1250), breaks = c(10, 30, 100, 300, 1000),
                labels = c("10", "30", "100", "300", "1000"), expand = c(0, 0)) +
  scale_y_continuous(limits = c(24, 92), breaks = c(30, 45, 60, 75, 90), expand = c(0, 0)) +
  labs(tag = "b",
       title = expression(paste(bold("3D pose capability vs. runtime ("), bolditalic("n"), bold(" = 242)"))),
       x = "Median wall time per complex (s, log10)",
       y = "Top-1 hit rate (%)") +
  theme_f6(grid_x = TRUE, grid_y = TRUE, tag_x = 0.012, right_pt = 6.5) +
  theme(
    legend.position   = "bottom",
    legend.key.width  = unit(8.0, "pt"),
    legend.key.height = unit(5.2, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1))

# ==============================================================================
# Panel c: Mutation ROC-AUC vs. per-case runtime across AgroDock tiers
# ==============================================================================
df_e <- read.csv(file.path(src_dir, "fig6_e_mut_pareto.csv"), stringsAsFactors = FALSE)
df_c_long <- rbind(
  data.frame(wall_s = df_e$mut_median_wall_s, val = df_e$mut_test164_roc_auc,
             tier = df_e$tier_id, metric = "ROC-AUC (Test-164)", stringsAsFactors = FALSE),
  data.frame(wall_s = df_e$mut_median_wall_s, val = df_e$mut_test164_pr_auc,
             tier = df_e$tier_id, metric = "PR-AUC (Test-164)", stringsAsFactors = FALSE)
)
df_c_long$metric_f <- factor(df_c_long$metric, levels = c("ROC-AUC (Test-164)", "PR-AUC (Test-164)"))

df_c_roc_lbl <- data.frame(
  x = df_e$mut_median_wall_s,
  y = df_e$mut_test164_roc_auc - c(0.014, 0.015, 0.015),
  hj = c(0.05, 0.5, 0.95),
  lbl = sprintf("%s\n%.3f", df_e$tier_id, df_e$mut_test164_roc_auc),
  stringsAsFactors = FALSE
)
df_c_pr_lbl <- data.frame(
  x = df_e$mut_median_wall_s,
  y = df_e$mut_test164_pr_auc + c(0.013, 0.014, 0.013),
  hj = c(0.05, 0.5, 0.95),
  lbl = sprintf("%.3f", df_e$mut_test164_pr_auc),
  stringsAsFactors = FALSE
)

p_c <- ggplot(df_c_long, aes(x = wall_s, y = val, colour = metric_f, shape = metric_f)) +
  annotate("rect", xmin = 7.4, xmax = 9.3, ymin = -Inf, ymax = Inf, fill = "#FDF5E6", colour = NA) +
  annotate("text", x = 8.37, y = 0.576, hjust = 0.5, vjust = 0.5,
           label = "Sweet spot (8.4 s)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 2.4, stroke = 0) +
  geom_text(data = df_c_roc_lbl, aes(x = x, y = y, label = lbl, hjust = hj),
            inherit.aes = FALSE, vjust = 1, lineheight = 0.92,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  geom_text(data = df_c_pr_lbl, aes(x = x, y = y, label = lbl, hjust = hj),
            inherit.aes = FALSE, vjust = 0,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  scale_colour_manual(values = c("ROC-AUC (Test-164)" = P$blue_dark,
                                 "PR-AUC (Test-164)"  = P$amber_dark),
                      name = NULL) +
  scale_shape_manual(values = c("ROC-AUC (Test-164)" = 16,
                                "PR-AUC (Test-164)"  = 18),
                     name = NULL) +
  scale_x_continuous(limits = c(2.6, 13.0), breaks = c(3, 5, 7, 9, 11, 13), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.555, 0.865), breaks = c(0.60, 0.65, 0.70, 0.75, 0.80, 0.85), expand = c(0, 0)) +
  labs(tag = "c",
       title = expression(paste(bold("Mutation resistance capability vs. runtime ("), bolditalic("n"), bold(" = 164)"))),
       x = "Median wall time per mutation (s)",
       y = "AUC metric") +
  theme_f6(grid_x = TRUE, grid_y = TRUE, tag_x = 0.012, right_pt = 6.5) +
  theme(
    legend.position   = "bottom",
    legend.key.size   = unit(5.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1))

# ==============================================================================
# Panel d: Per-case runtime distribution and selective gating
# ==============================================================================
df_f <- read.csv(file.path(src_dir, "fig6_f_module_runtime.csv"), stringsAsFactors = FALSE)
df_f <- df_f[order(df_f$order), ]
df_f$item_label[df_f$item_label == "Mut: AgroDock-Pro (GPU)"] <- "Mut: AgroDock-Pro (All, n = 264)"
df_f$item_f <- factor(df_f$item_label, levels = rev(df_f$item_label))
df_f$is_amort <- grepl("amortized", df_f$item_label)
df_f$pt_x <- ifelse(df_f$is_amort, df_f$mean_s, df_f$median_s)
df_f$seg_lo <- pmax(df_f$p25_s, 1.8)
df_f$seg_hi <- pmax(df_f$p75_s, 1.8)
df_f$wisk_lo <- pmax(ifelse(df_f$is_amort, df_f$mean_s, df_f$p25_s), 1.8)
df_f$wisk_hi <- pmax(df_f$p90_s, 1.8)
df_f$col_hex <- ifelse(df_f$is_amort, P$red_alert,
                ifelse(df_f$category == "End-to-End Tiers", P$blue_dark, P$blue_mid))
df_f$stat_type <- ifelse(df_f$is_amort, "Amortized mean",
                  ifelse(df_f$category == "End-to-End Tiers", "Tier median", "Stage median"))
df_f$stat_type_f <- factor(df_f$stat_type, levels = c("Tier median", "Stage median", "Amortized mean"))
df_f$lbl_expr <- ifelse(
  df_f$is_amort,
  sprintf("'mean %.1f s (26%%)'", df_f$mean_s),
  ifelse(grepl("triggered", df_f$item_label),
         sprintf("'med %.1f s ('*italic('n')*' = %d)'", df_f$median_s, df_f$n),
         sprintf("'med %.1f s'", df_f$median_s))
)

y_d_lbls <- stats::setNames(as.list(levels(df_f$item_f)), levels(df_f$item_f))
y_d_lbls[["Mut: AgroDock-Pro (All, n = 264)"]] <- expression(paste("Mut: AgroDock-Pro (All, ", italic("n"), " = 264)"))

p_d <- ggplot(df_f, aes(y = item_f)) +
  annotate("rect", xmin = 0.65, xmax = 36000, ymin = 0.45, ymax = 4.48, fill = "#F5F7FA", colour = NA) +
  geom_hline(yintercept = 4.48, colour = P$gray_line, linewidth = 0.40) +
  geom_segment(aes(x = wisk_lo, xend = wisk_hi, yend = item_f, colour = col_hex),
               linewidth = 0.42) +
  geom_segment(data = df_f[!df_f$is_amort, ],
               aes(x = seg_lo, xend = seg_hi, yend = item_f, colour = col_hex),
               linewidth = 2.2, alpha = 0.42) +
  geom_point(aes(x = pt_x, shape = stat_type_f, fill = stat_type_f, colour = stat_type_f),
             size = 2.2, stroke = 0.65) +
  geom_text(aes(x = pmax(wisk_hi, pt_x) * 1.15, label = lbl_expr, colour = col_hex),
            parse = TRUE, hjust = 0, vjust = 0.5, show.legend = FALSE,
            family = "Arial", size = pt(6.5)) +
  annotate("text", x = 0.78, y = 2.45, hjust = 0, vjust = 0.5,
           label = "61.2% phys-ret.\n74.0% PTX saved", lineheight = 0.96,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert) +
  scale_colour_manual(values = c("Tier median"    = P$blue_dark,
                                 "Stage median"   = P$blue_mid,
                                 "Amortized mean" = P$red_alert,
                                 setNames(c(P$blue_dark, P$blue_mid, P$red_alert),
                                          c(P$blue_dark, P$blue_mid, P$red_alert))),
                      breaks = c("Tier median", "Stage median", "Amortized mean"),
                      name = NULL) +
  scale_fill_manual(values = c("Tier median"    = P$blue_dark,
                               "Stage median"   = P$blue_mid,
                               "Amortized mean" = "#FFFFFF"),
                    breaks = c("Tier median", "Stage median", "Amortized mean"),
                    name = NULL) +
  scale_shape_manual(values = c("Tier median"    = 16,
                                "Stage median"   = 16,
                                "Amortized mean" = 23),
                     breaks = c("Tier median", "Stage median", "Amortized mean"),
                     name = NULL) +
  scale_x_log10(limits = c(0.65, 36000), breaks = c(3, 10, 30, 100, 1000, 3000),
                labels = c("3", "10", "30", "100", "1k", "3k"), expand = c(0, 0)) +
  scale_y_discrete(labels = y_d_lbls, expand = expansion(add = c(0.55, 0.55))) +
  labs(tag = "d",
       title = "Cross-hardware runtime & on-demand gating",
       x = "Wall time per case (s, log10; IQR/P90)", y = NULL) +
  theme_f6(grid_x = TRUE, tag_x = 0.012, right_pt = 12.0) +
  theme(
    legend.position   = "bottom",
    legend.key.size   = unit(5.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), fill = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# ==============================================================================
# Panel e: Tiered capability coverage matrix
# ==============================================================================
df_cap <- read.csv(file.path(src_dir, "fig6_e_capability_matrix.csv"), stringsAsFactors = FALSE)
tier_x_lbls <- c(
  "Fast"     = "Fast\n(CPU PC)",
  "Standard" = "Standard\n(12 GB)",
  "Pro"      = "Pro\n(20 GB)"
)
df_cap$norm_score <- suppressWarnings(as.numeric(df_cap$norm_score))
df_cap$tier_f <- factor(unname(tier_x_lbls[df_cap$tier_id]), levels = unname(tier_x_lbls))
m_ord <- df_cap[!duplicated(df_cap$metric_order), ]
m_ord <- m_ord[order(m_ord$metric_order), ]
df_cap$metric_f <- factor(df_cap$metric_label, levels = rev(m_ord$metric_label))
df_cap$txt_col <- ifelse(is.na(df_cap$norm_score), P$gray_mid,
                  ifelse(df_cap$norm_score >= 0.58, "#FFFFFF", "#111111"))
df_cap_best <- df_cap[df_cap$is_best == 1L, ]

p_e <- ggplot(df_cap, aes(x = tier_f, y = metric_f, fill = norm_score)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.85) +
  geom_tile(data = df_cap_best, aes(x = tier_f, y = metric_f),
            width = 0.90, height = 0.88,
            fill = NA, colour = P$amber_dark, linewidth = 0.65, inherit.aes = FALSE) +
  geom_text(aes(label = display_label, colour = txt_col),
            family = "Arial", fontface = "plain", size = pt(6.5)) +
  scale_colour_identity() +
  scale_fill_gradientn(colours = c("#F5F7FA", P$blue_pale, P$blue_mid, P$blue_dark),
                       limits = c(0, 1), breaks = c(0, 0.5, 1.0),
                       labels = c("Low", "Mid", "High"), na.value = "#F5F7FA",
                       name = "Relative score (* best)") +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(tag = "e",
       title = "Tier capability scorecard across core tasks",
       x = "Deployment tier", y = NULL) +
  theme_f6(tag_x = 0.012, right_pt = 6.5) +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    legend.position   = "bottom",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.key.width  = unit(15, "pt"),
    legend.key.height = unit(4.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    legend.box.margin = margin(t = 0, b = 0, unit = "pt")
  )

# ==============================================================================
# Assemble rows and export (183 x 188 mm, 600 dpi)
# ==============================================================================
row1 <- p_a
row2 <- cowplot::plot_grid(p_b, p_c, nrow = 1, rel_widths = c(1.04, 0.96), align = "h")
row3 <- cowplot::plot_grid(p_d, p_e, nrow = 1, rel_widths = c(1.04, 0.96), align = "h")

fig6 <- cowplot::plot_grid(row1, row2, row3, ncol = 1, rel_heights = c(0.84, 1.04, 1.04))

save_pub(fig6, out_base, w_mm = 183, h_mm = 188, dpi = 600)
