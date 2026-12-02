#!/usr/bin/env Rscript
# Fig. S3: Supplementary pose-docking ECDF curves, PoseBusters breakdowns, and per-case comparisons.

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
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS3_pose_benchmark_supplement")
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

P <- PAL_UNIFIED
SZ_LBL <- 6.5

METHOD_LEVELS <- c("AgroDock", "Boltz-2", "GNINA", "Vina", "InterFormer", "DiffDock-L")
METHOD_MAP <- c(
  "agrodock"      = "AgroDock",
  "boltz2"        = "Boltz-2",
  "st_gnina"      = "GNINA",
  "autodock_vina" = "Vina",
  "interformer"   = "InterFormer",
  "diffdock"      = "DiffDock-L"
)
METHOD_COL <- c(
  "AgroDock"    = P$blue_dark,
  "Boltz-2"     = P$amber_dark,
  "GNINA"       = P$blue_mid,
  "Vina"        = "#89A7C2",
  "InterFormer" = P$gray_mid,
  "DiffDock-L"  = "#A8B0BC"
)

theme_s3 <- function(grid_x = FALSE, grid_y = FALSE) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.015, 0.995),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      legend.location   = "plot",
      strip.text        = element_text(family = "Arial", face = "plain", size = 7.0,
                                       colour = "#111111", margin = margin(t = 0, b = 1.8, unit = "pt")),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
    )
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: Continuous ligand RMSD ECDF curves (0-10 A)
# ==============================================================================
df_a_raw <- read.csv(file.path(src_dir, "ed_fig2_rmsd_ecdf.csv"), stringsAsFactors = FALSE)
df_a_raw <- df_a_raw[df_a_raw$method != "protenix", ]
# Retain finite RMSD transitions below 10 A and extend horizontally to 10.0 A
df_a_lt10 <- df_a_raw[df_a_raw$rmsd_cap < 10.0, ]
tail_rows <- do.call(rbind, lapply(split(df_a_lt10, list(df_a_lt10$dataset, df_a_lt10$method)), function(sub) {
  if (nrow(sub) == 0) return(NULL)
  data.frame(
    dataset = sub$dataset[1],
    method = sub$method[1],
    rmsd_cap = 10.0,
    cum_frac_pct = max(sub$cum_frac_pct),
    stringsAsFactors = FALSE
  )
}))
df_a <- rbind(df_a_lt10, tail_rows)
df_a$m_short <- factor(METHOD_MAP[df_a$method], levels = METHOD_LEVELS)
ds_expr_map <- c(
  "PB-Unseen-160 (n=160)" = 'paste("PB-Unseen-160 (", italic("n"), " = 160)")',
  "AgroBench-Pose (n=82)" = 'paste("AgroBench-Pose (", italic("n"), " = 82)")'
)
df_a$ds_lbl <- factor(ds_expr_map[df_a$dataset], levels = unname(ds_expr_map))

p_a <- ggplot(df_a, aes(x = rmsd_cap, y = cum_frac_pct, colour = m_short)) +
  geom_vline(xintercept = 1.0, colour = P$gray_mid, linetype = "dotted", linewidth = 0.35) +
  geom_vline(xintercept = 2.0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_step(linewidth = 0.72) +
  facet_wrap(~ds_lbl, nrow = 1, labeller = label_parsed) +
  scale_colour_manual(values = METHOD_COL, breaks = METHOD_LEVELS) +
  scale_x_continuous(limits = c(0, 10), breaks = c(0, 2, 4, 6, 8, 10)) +
  scale_y_continuous(limits = c(0, 100), breaks = c(0, 25, 50, 75, 100)) +
  labs(tag = "a", title = "Cumulative RMSD distributions",
       x = "Ligand heavy-atom RMSD (\u00C5)", y = "Cumulative fraction (%)") +
  theme_s3(grid_x = TRUE, grid_y = TRUE) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(8.0, "pt"),
    legend.spacing.x = unit(5.0, "pt"),
    legend.spacing.y = unit(1.5, "pt"),
    legend.text      = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#111111"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE))

# ==============================================================================
# Panel b: PoseBusters six-check violation breakdown
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "ed_fig5_pb_checks.csv"), stringsAsFactors = FALSE)
rule_map <- c(
  "minimum_distance_to_protein" = "Min. dist. clash",
  "volume_overlap_with_protein" = "Volume overlap",
  "internal_energy"             = "Internal energy",
  "internal_steric_clash"       = "Internal clash",
  "double_bond_stereochemistry" = "Double-bond stereo",
  "empty_pose"                  = "Empty output"
)
df_b$r_lbl <- factor(rule_map[df_b$rule], levels = rev(unname(rule_map)))
df_b$m_short <- factor(METHOD_MAP[df_b$method], levels = METHOD_LEVELS)
df_b$ds_lbl <- factor(df_b$dataset, levels = c("PB-Unseen-160", "AgroBench-Pose"))

p_b <- ggplot(df_b, aes(x = m_short, y = r_lbl, fill = fail_pct)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.1f", fail_pct),
                colour = fail_pct >= 26),
            family = "Arial", fontface = "plain", size = pt(SZ_LBL)) +
  facet_wrap(~ds_lbl, nrow = 1) +
  scale_colour_manual(values = c("FALSE" = "#111111", "TRUE" = "#FFFFFF"), guide = "none") +
  scale_fill_gradientn(
    colours = c("#F7F8FA", "#F3C4C6", P$red_alert),
    limits = c(0, 70), breaks = c(0, 35, 70),
    name = "Fail (%)"
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(tag = "b", title = "PoseBusters physical failure rate (%)", x = NULL, y = NULL) +
  theme_s3() +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    panel.spacing     = unit(4.0, "pt"),
    axis.text.x       = element_text(family = "Arial", face = "plain", angle = 38, hjust = 1, vjust = 1, size = 7.0),
    legend.position   = "bottom",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.text       = element_text(family = "Arial", face = "plain", size = 6.5),
    legend.key.width  = unit(14, "pt"),
    legend.key.height = unit(4.5, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt"),
    plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = 5.0,
                               b = PANEL_MARGIN_PT[["b"]], l = 2.5, unit = "pt")
  )

# ==============================================================================
# Panel c: Per-case Apo-Holo induced-fit refinement across 12 pairs
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "fig3c_apo_holo_ifd.csv"), stringsAsFactors = FALSE)
t_clean_map <- c(
  "HPPD_At" = "AtHPPD", "EPSPS" = "EPSPS", "ACCase_CT" = "ACCase-CT",
  "AChE_Dm" = "DmAChE", "AChE_Ag" = "AgAChE", "PYL2_At" = "AtPYL2",
  "TIR1_At" = "AtTIR1", "OsD14" = "OsD14", "GST_Zm" = "ZmGST",
  "CHS_Ms"  = "MsCHS",  "PYR1_At" = "AtPYR1"
)
df_c$t_clean <- ifelse(df_c$target %in% names(t_clean_map), t_clean_map[df_c$target], df_c$target)
df_c$lbl <- sprintf("%s %s (C\u03B1 %.2f \u00C5)", df_c$apo_pdb, df_c$t_clean, df_c$ca_rmsd_A)
df_c$ord_key <- ifelse(is.na(df_c$apo_agrodock_rmsd), 99, df_c$apo_agrodock_rmsd)
df_c <- df_c[order(df_c$ord_key), ]
df_c$lbl <- factor(df_c$lbl, levels = rev(df_c$lbl))

CAP_C <- 16.0
c_long <- rbind(
  data.frame(lbl = df_c$lbl, method = "AgroDock", rmsd = df_c$apo_agrodock_rmsd, stringsAsFactors = FALSE),
  data.frame(lbl = df_c$lbl, method = "Boltz-2",  rmsd = df_c$apo_boltz2_rmsd,   stringsAsFactors = FALSE),
  data.frame(lbl = df_c$lbl, method = "GNINA",    rmsd = df_c$apo_gnina_rmsd,    stringsAsFactors = FALSE),
  data.frame(lbl = df_c$lbl, method = "Vina",     rmsd = df_c$apo_vina_rmsd,     stringsAsFactors = FALSE)
)
c_long$is_empty <- is.na(c_long$rmsd)
c_long$x_plot <- ifelse(c_long$is_empty, CAP_C + 1.4, pmin(c_long$rmsd, CAP_C + 0.45))
c_long$method <- factor(c_long$method, levels = c("AgroDock", "Boltz-2", "GNINA", "Vina"))

p_c <- ggplot(c_long, aes(x = x_plot, y = lbl, colour = method, shape = method)) +
  annotate("rect", xmin = 0, xmax = 2.0, ymin = 0.4, ymax = 12.6, fill = "#EEF4FA", colour = NA) +
  geom_vline(xintercept = 2.0, colour = P$blue_dark, linetype = "dashed", linewidth = 0.40) +
  geom_vline(xintercept = CAP_C + 0.85, colour = P$gray_line, linewidth = 0.35) +
  geom_point(size = 2.0, stroke = 0) +
  annotate("text", x = 2.3, y = 12.25, hjust = 0, label = "2.0 \u00C5",
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$blue_dark) +
  annotate("text", x = CAP_C + 1.4, y = 12.35, hjust = 0.5, label = "Empty",
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$gray_mid) +
  scale_colour_manual(values = METHOD_COL[c("AgroDock", "Boltz-2", "GNINA", "Vina")]) +
  scale_shape_manual(values = c("AgroDock" = 16, "Boltz-2" = 18, "GNINA" = 17, "Vina" = 15)) +
  scale_x_continuous(limits = c(0, CAP_C + 2.4), breaks = c(0, 2, 5, 10, 15),
                     labels = c("0", "2", "5", "10", "\u226515")) +
  labs(tag = "c",
       title = expression(paste(bold("Apo\u2013Holo induced-fit pairs ("), bolditalic("n"), bold(" = 12)"))),
       x = "Apo-receptor docking RMSD (\u00C5)", y = NULL) +
  theme_s3(grid_x = TRUE, grid_y = TRUE) +
  theme(
    legend.position = "bottom",
    legend.margin   = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# ==============================================================================
# Panel d: Per-case paired RMSD comparison between AgroDock and Boltz-2 (n = 242)
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "figs3d_paired_242.csv"), stringsAsFactors = FALSE)
CAP_D <- 12.0
POS_EMPTY <- 13.5
df_d$x_agro <- ifelse(df_d$agrodock_empty, POS_EMPTY, pmin(df_d$agrodock_rmsd, CAP_D + 0.30))
df_d$y_bz   <- ifelse(df_d$boltz2_empty,   POS_EMPTY, pmin(df_d$boltz2_rmsd,   CAP_D + 0.30))
df_d$ds_lbl <- factor(df_d$dataset, levels = c("PB-Unseen-160", "AgroBench-Pose"))

p_d <- ggplot(df_d, aes(x = x_agro, y = y_bz, colour = ds_lbl, shape = ds_lbl)) +
  geom_abline(slope = 1, intercept = 0, colour = P$gray_mid, linetype = "dotted", linewidth = 0.38) +
  geom_vline(xintercept = 2.0, colour = P$blue_dark, linetype = "dashed", linewidth = 0.38) +
  geom_vline(xintercept = CAP_D + 0.70, colour = P$gray_line, linetype = "solid", linewidth = 0.38) +
  geom_hline(yintercept = 2.0, colour = P$amber_dark, linetype = "dashed", linewidth = 0.38) +
  geom_hline(yintercept = CAP_D + 0.70, colour = P$gray_line, linetype = "solid", linewidth = 0.38) +
  geom_point(size = 1.70, stroke = 0, alpha = 0.85) +
  annotate("text", x = 3.0, y = 11.4, hjust = 0, label = "AgroDock-only: 37 (16 Boltz-2 empty)",
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$blue_dark) +
  annotate("text", x = 11.5, y = 0.9, hjust = 1, vjust = 0, label = "Boltz-2-only: 10",
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$amber_dark) +
  annotate("text", x = 11.4, y = 3.6, hjust = 1, parse = TRUE,
           label = 'paste(italic("P"), " = 9.85e-5")',
           family = "Arial", size = pt(SZ_LBL), colour = P$gray_dark) +
  annotate("text", x = POS_EMPTY, y = 1.0, label = "Empty", angle = 90, hjust = 0,
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$gray_mid) +
  annotate("text", x = 6.8, y = 14.35, label = "Empty", hjust = 0.5,
           family = "Arial", fontface = "plain", size = pt(SZ_LBL), colour = P$gray_mid) +
  scale_colour_manual(values = c("PB-Unseen-160" = P$blue_dark, "AgroBench-Pose" = P$amber_dark)) +
  scale_shape_manual(values = c("PB-Unseen-160" = 16, "AgroBench-Pose" = 17)) +
  scale_x_continuous(limits = c(0, POS_EMPTY + 0.9), breaks = c(0, 2, 5, 10, 12),
                     labels = c("0", "2", "5", "10", "\u226512")) +
  scale_y_continuous(limits = c(0, POS_EMPTY + 1.15), breaks = c(0, 2, 5, 10, 12),
                     labels = c("0", "2", "5", "10", "\u226512")) +
  labs(tag = "d",
       title = expression(paste(bold("Per-case paired comparison ("), bolditalic("n"), bold(" = 242)"))),
       x = "AgroDock RMSD (\u00C5)", y = "Boltz-2 RMSD (\u00C5)") +
  theme_s3(grid_x = TRUE, grid_y = TRUE) +
  theme(
    legend.position = "bottom",
    legend.margin   = margin(t = 1, b = 0, unit = "pt"),
    plot.margin     = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                             b = PANEL_MARGIN_PT[["b"]], l = 12.0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(0.86, 1.14), align = "h", axis = "tb")
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(1.06, 0.96), align = "h", axis = "tb")
figs3 <- cowplot::plot_grid(row1, row2, ncol = 1, rel_heights = c(0.96, 1.04))

save_pub(figs3, out_base, w_mm = 183, h_mm = 188, dpi = 600)
