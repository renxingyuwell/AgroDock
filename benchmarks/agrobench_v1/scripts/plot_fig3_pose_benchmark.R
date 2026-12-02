#!/usr/bin/env Rscript
# Fig. 3: Pose docking accuracy across PB-Unseen-160 (n = 160) and AgroBench-Pose (n = 82).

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

src_dir   <- Sys.getenv("AGROBENCH_SOURCE_DATA_DIR", unset = DEFAULT_SRC_DIR)
asset_dir <- DEFAULT_ASSETS_DIR
out_base  <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig3_pose_blind_benchmark")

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
METHOD_SHP <- c(
  "AgroDock"    = 16,
  "Boltz-2"     = 18,
  "GNINA"       = 17,
  "Vina"        = 15,
  "InterFormer" = 1,
  "DiffDock-L"  = 4
)

theme_f3 <- function(grid_x = FALSE, grid_y = FALSE, left_pt = PANEL_MARGIN_PT[["l"]], bot_pt = PANEL_MARGIN_PT[["b"]]) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.015, 0.995),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      legend.location   = "plot",
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = bot_pt, l = left_pt, unit = "pt")
    )
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: PB-Unseen-160 (n = 160) and SeqID < 30% (n = 116) hit rates with PB-valid column
# ==============================================================================
df_a <- read.csv(file.path(src_dir, "fig2a_pb_unseen160_main.csv"), stringsAsFactors = FALSE)
df_a <- df_a[df_a$method != "protenix", ]
df_a$m_short <- factor(METHOD_MAP[df_a$method], levels = rev(METHOD_LEVELS))
df_a$cohort_lbl <- factor(
  ifelse(df_a$cohort == "all", "Full (n = 160)", "SeqID < 30% (n = 116)"),
  levels = c("SeqID < 30% (n = 116)", "Full (n = 160)")
)

df_a_pb <- df_a[df_a$cohort == "all", ]
df_a_pb$pb_txt <- sprintf("%.1f%%", df_a_pb$pb_valid_pct)
df_a_pb$pb_col <- ifelse(df_a_pb$m_short == "AgroDock", P$blue_dark,
                  ifelse(df_a_pb$pb_valid_pct < 50, P$red_alert, P$gray_dark))
df_a_pb$pb_face <- ifelse(df_a_pb$m_short == "AgroDock", "bold", "plain")

p_a <- ggplot(df_a, aes(x = top1_hit_pct, y = m_short, fill = cohort_lbl)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.58, colour = NA) +
  geom_errorbar(
    aes(xmin = ci95_low, xmax = ci95_high, y = m_short),
    orientation = "y",
    position = position_dodge(width = 0.68), width = 0.18,
    linewidth = 0.35, colour = "#374151"
  ) +
  geom_text(
    aes(x = ci95_high + 1.4, label = sprintf("%.1f%%", top1_hit_pct)),
    position = position_dodge(width = 0.68), hjust = 0,
    family = "Arial", fontface = "plain", size = pt(6.2), colour = "#1F2937"
  ) +
  # Exact McNemar comparison bracket
  annotate("segment", x = 105.5, xend = 107.2, y = 6.17, yend = 6.17, linewidth = 0.32, colour = P$blue_dark) +
  annotate("segment", x = 107.2, xend = 107.2, y = 5.17, yend = 6.17, linewidth = 0.32, colour = P$blue_dark) +
  annotate("segment", x = 105.5, xend = 107.2, y = 5.17, yend = 5.17, linewidth = 0.32, colour = P$blue_dark) +
  annotate("text", x = 108.4, y = 5.83, label = "P =", hjust = 0,
           family = "Arial", fontface = "italic", size = pt(5.8), colour = P$blue_dark) +
  annotate("text", x = 108.4, y = 5.47, label = "0.0013", hjust = 0,
           family = "Arial", fontface = "plain", size = pt(5.8), colour = P$blue_dark) +
  # Right-aligned PB-valid percentage column
  geom_vline(xintercept = 123.5, colour = P$gray_line, linewidth = 0.35, linetype = "solid") +
  annotate("text", x = 134.5, y = 6.58, label = "PB-valid",
           family = "Arial", fontface = "bold", size = pt(6.2), colour = P$gray_dark, hjust = 0.5) +
  geom_text(
    data = df_a_pb,
    aes(x = 134.5, y = m_short, label = pb_txt, colour = pb_col, fontface = pb_face),
    inherit.aes = FALSE, hjust = 0.5, family = "Arial", size = pt(6.2)
  ) +
  scale_colour_identity() +
  scale_fill_manual(
    values = c("Full (n = 160)" = P$blue_dark, "SeqID < 30% (n = 116)" = P$blue_pale),
    breaks = c("Full (n = 160)", "SeqID < 30% (n = 116)")
  ) +
  scale_x_continuous(limits = c(0, 145), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  coord_cartesian(ylim = c(0.5, 6.75), clip = "off") +
  labs(
    tag = "a",
    title = "General blind docking (PB-Unseen-160)",
    x = "Top-1 success rate (%)",
    y = NULL
  ) +
  theme_f3(grid_x = TRUE) +
  theme(
    plot.tag.position = c(0.013, 0.995),
    legend.position = "bottom",
    legend.location = "plot",
    legend.key.size = unit(5.5, "pt"),
    legend.margin   = margin(t = 2, b = 0, unit = "pt")
  )

# ==============================================================================
# Panel b: PB-Unseen-160 stratified hit-rate heatmap (7 strata x 6 methods)
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "fig2d_strata_heatmap.csv"), stringsAsFactors = FALSE)
df_b <- df_b[df_b$stratum != "seq_lt_30", ]
str_map <- c(
  "single_chain" = "Single-chain (76)",
  "multi_chain"  = "Multi-chain (84)",
  "no_cofactor"  = "No cofactor (80)",
  "cofactor"     = "With cofactor (80)",
  "rigid_le4"    = "Rigid \u22644 (76)",
  "med_5_9"      = "Med 5\u20139 (66)",
  "flex_ge10"    = "Flex \u226510 (18)"
)
df_b$s_lbl <- factor(str_map[df_b$stratum], levels = rev(unname(str_map)))
df_b$m_short <- factor(METHOD_MAP[df_b$method], levels = METHOD_LEVELS)

p_b <- ggplot(df_b, aes(x = m_short, y = s_lbl, fill = top1_hit_pct)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.7) +
  geom_hline(yintercept = c(3.5, 5.5), colour = "#FFFFFF", linewidth = 1.6) +
  geom_rect(aes(xmin = 0.52, xmax = 1.48, ymin = 0.52, ymax = 7.48),
            inherit.aes = FALSE, fill = NA, colour = P$blue_dark, linewidth = 0.65) +
  geom_text(
    aes(label = sprintf("%.1f", top1_hit_pct), colour = top1_hit_pct >= 68),
    family = "Arial", fontface = "plain", size = pt(SZ_LBL)
  ) +
  scale_colour_manual(values = c("FALSE" = "#111111", "TRUE" = "#FFFFFF"), guide = "none") +
  scale_fill_gradientn(
    colours = c("#F4F7FA", "#9BBAD8", P$blue_dark),
    limits = c(0, 100), breaks = c(0, 50, 100),
    name = "Top-1 (%)"
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(tag = "b", title = "Difficulty stratification (RotB)", x = NULL, y = NULL) +
  theme_f3() +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    axis.text.x       = element_text(angle = 26, hjust = 1, vjust = 1, size = 7.0),
    legend.position   = "bottom",
    legend.location   = "plot",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.key.width  = unit(15, "pt"),
    legend.key.height = unit(4.5, "pt"),
    legend.margin     = margin(t = 2, b = 0, unit = "pt")
  )

# ==============================================================================
# Panel c: AgroBench-Pose overall, holo, and five agricultural domains
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "fig3a_agro_pose_domains.csv"), stringsAsFactors = FALSE)
df_c <- df_c[df_c$method != "protenix", ]
df_ch_raw <- read.csv(file.path(src_dir, "fig3b_agro_pose_challenges.csv"), stringsAsFactors = FALSE)
df_holo <- df_ch_raw[df_ch_raw$challenge == "holo_only", c("method", "top1_hit_pct")]
df_holo$slice <- "holo_only"
df_holo$row_lbl <- "Holo crystal (70)"

dom_map <- c(
  "all"                   = "All Pose (82)",
  "domain_insecticide"    = "Insecticide (16)",
  "domain_phytohormone"   = "Phytohormone (19)",
  "domain_herbicide"      = "Herbicide (20)",
  "domain_fungicide"      = "Fungicide (14)",
  "domain_forestry_detox" = "Forestry/Detox (13)"
)
df_c_sub <- df_c[, c("slice", "method", "top1_hit_pct")]
df_c_sub$row_lbl <- dom_map[df_c_sub$slice]
df_c_all <- rbind(df_c_sub, df_holo)
df_c_all$row_lbl <- ifelse(df_c_all$row_lbl == "Holo crystal (70)", "Holo (70)", df_c_all$row_lbl)

c_levels <- rev(c(
  "All Pose (82)", "Holo (70)",
  "Insecticide (16)", "Phytohormone (19)",
  "Herbicide (20)", "Fungicide (14)", "Forestry/Detox (13)"
))
df_c_all$row_lbl <- factor(df_c_all$row_lbl, levels = c_levels)
df_c_all$m_short <- factor(METHOD_MAP[df_c_all$method], levels = METHOD_LEVELS)

rng_c <- aggregate(top1_hit_pct ~ row_lbl, data = df_c_all, FUN = function(z) c(min = min(z), max = max(z)))
rng_c_df <- data.frame(row_lbl = rng_c$row_lbl, xmin = rng_c$top1_hit_pct[, "min"], xmax = rng_c$top1_hit_pct[, "max"])
agro_c <- df_c_all[df_c_all$m_short == "AgroDock", ]
agro_c$lbl <- ifelse(agro_c$row_lbl == "Holo (70)", "70.0% (P=0.022)", sprintf("%.1f%%", agro_c$top1_hit_pct))

p_c <- ggplot() +
  geom_segment(data = rng_c_df, aes(x = xmin, xend = xmax, y = row_lbl, yend = row_lbl),
               colour = P$gray_line, linewidth = 0.95) +
  geom_hline(yintercept = 5.5, colour = P$gray_mid, linewidth = 0.35, linetype = "dashed") +
  geom_point(data = df_c_all[df_c_all$m_short != "AgroDock", ],
             aes(x = top1_hit_pct, y = row_lbl, colour = m_short, shape = m_short),
             size = 1.9, stroke = 0.65) +
  geom_point(data = agro_c,
             aes(x = top1_hit_pct, y = row_lbl, colour = m_short, shape = m_short),
             size = 2.45) +
  geom_text(data = agro_c,
            aes(x = top1_hit_pct + 2.4, y = row_lbl, label = lbl),
            hjust = 0, family = "Arial", fontface = "bold", size = pt(6.0),
            colour = P$blue_dark) +
  scale_colour_manual(values = METHOD_COL, breaks = METHOD_LEVELS) +
  scale_shape_manual(values = METHOD_SHP, breaks = METHOD_LEVELS) +
  scale_x_continuous(limits = c(-3, 106), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  labs(tag = "c", title = "AgroBench-Pose domains", x = "Top-1 success rate (%)", y = NULL) +
  theme_f3(grid_x = TRUE, bot_pt = 1.0) +
  theme(
    plot.tag.position = c(0.015, 0.995),
    plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = 3.5, b = 1.0, l = PANEL_MARGIN_PT[["l"]], unit = "pt"),
    legend.position   = "bottom"
  ) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(size = 2.2)),
         shape  = guide_legend(nrow = 1))

leg_row2 <- cowplot::get_legend(
  p_c + theme(legend.position = "bottom",
              legend.spacing.x = unit(5, "pt"),
              legend.margin   = margin(t = 0, b = 2.5, unit = "pt"),
              legend.text     = element_text(size = 6.5, family = "Arial"))
)
p_c_noleg <- p_c + theme(legend.position = "none")

# ==============================================================================
# Panel d: AgroBench-Pose structural microenvironment challenge subsets
# ==============================================================================
ch_map <- c(
  "challenge_membrane_channel"       = "Membrane (12)",
  "challenge_metal_heme"             = "Metal/Heme (31)",
  "challenge_cofactor_ternary"       = "Cofactor (32)",
  "challenge_conserved_water_bridge" = "Water bridge (33)",
  "challenge_apo_holo_induced_fit"   = "Apo\u2013Holo (12)"
)
df_d <- df_ch_raw[df_ch_raw$challenge %in% names(ch_map), ]
df_d$row_lbl <- factor(ch_map[df_d$challenge], levels = rev(unname(ch_map)))
df_d$m_short <- factor(METHOD_MAP[df_d$method], levels = METHOD_LEVELS)

rng_d <- aggregate(top1_hit_pct ~ row_lbl, data = df_d, FUN = function(z) c(min = min(z), max = max(z)))
rng_d_df <- data.frame(row_lbl = rng_d$row_lbl, xmin = rng_d$top1_hit_pct[, "min"], xmax = rng_d$top1_hit_pct[, "max"])
agro_d <- df_d[df_d$m_short == "AgroDock", ]
agro_d$xpos <- ifelse(agro_d$row_lbl == "Apo\u2013Holo (12)", agro_d$top1_hit_pct - 2.4, agro_d$top1_hit_pct + 2.4)
agro_d$hjust <- ifelse(agro_d$row_lbl == "Apo\u2013Holo (12)", 1.0, 0.0)
agro_d$lbl <- ifelse(agro_d$row_lbl == "Membrane (12)", "83.3%\n(+33.3 pp)", sprintf("%.1f%%", agro_d$top1_hit_pct))

p_d <- ggplot() +
  geom_segment(data = rng_d_df, aes(x = xmin, xend = xmax, y = row_lbl, yend = row_lbl),
               colour = P$gray_line, linewidth = 0.95) +
  geom_point(data = df_d[df_d$m_short != "AgroDock", ],
             aes(x = top1_hit_pct, y = row_lbl, colour = m_short, shape = m_short),
             size = 1.9, stroke = 0.65) +
  geom_point(data = agro_d,
             aes(x = top1_hit_pct, y = row_lbl, colour = m_short, shape = m_short),
             size = 2.45) +
  geom_text(data = agro_d,
            aes(x = xpos, y = row_lbl, label = lbl, hjust = hjust),
            family = "Arial", fontface = "bold", size = pt(6.0), colour = P$blue_dark, lineheight = 0.84) +
  scale_colour_manual(values = METHOD_COL, breaks = METHOD_LEVELS, guide = "none") +
  scale_shape_manual(values = METHOD_SHP, breaks = METHOD_LEVELS, guide = "none") +
  scale_x_continuous(limits = c(-3, 108), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  labs(tag = "d", title = "Agroforestry microenvironments", x = "Top-1 success rate (%)", y = NULL) +
  theme_f3(grid_x = TRUE, left_pt = 3.0, bot_pt = 1.0)

# ==============================================================================
# Panel e: Accuracy vs. PoseBusters validity trade-off across both benchmarks
# ==============================================================================
df_e <- read.csv(file.path(src_dir, "fig3e_accuracy_vs_pbvalid.csv"), stringsAsFactors = FALSE)
df_e$m_short <- factor(METHOD_MAP[df_e$method], levels = METHOD_LEVELS)
df_e$ds_lbl <- factor(ifelse(df_e$dataset == "PB-Unseen-160", "PB-Unseen-160 (n=160)", "AgroBench-Pose (n=82)"),
                      levels = c("PB-Unseen-160 (n=160)", "AgroBench-Pose (n=82)"))

df_e_seg <- merge(
  df_e[df_e$dataset == "PB-Unseen-160", c("m_short", "top1_hit_pct", "pb_valid_pct")],
  df_e[df_e$dataset == "AgroBench-Pose", c("m_short", "top1_hit_pct", "pb_valid_pct")],
  by = "m_short", suffixes = c("_pb", "_ag")
)

lbl_e <- data.frame(
  m_short = factor(METHOD_LEVELS, levels = METHOD_LEVELS),
  lx = c(88.5, 62.5, 41.0, 25.0, 28.0, 18.0),
  ly = c(78.5, 73.5, 81.5, 101.8, 57.5, 39.0),
  txt = c("AgroDock\n(78.1%)", "Boltz-2\n(66.9%)", "GNINA\n(45.5%)", "Vina", "InterFormer", "DiffDock-L"),
  stringsAsFactors = FALSE
)

p_e <- ggplot() +
  annotate("rect", xmin = 58, xmax = 100, ymin = 92, ymax = 104,
           fill = "#EEF4FA", colour = P$blue_pale, linetype = "dashed", linewidth = 0.35) +
  annotate("text", x = 98.0, y = 93.2, hjust = 1, vjust = 0, label = "Ideal regime",
           family = "Arial", fontface = "plain", size = pt(5.8), colour = P$blue_mid) +
  geom_segment(data = df_e_seg,
               aes(x = top1_hit_pct_pb, y = pb_valid_pct_pb,
                   xend = top1_hit_pct_ag, yend = pb_valid_pct_ag, colour = m_short),
               linewidth = 0.75, alpha = 0.85) +
  geom_point(data = df_e,
             aes(x = top1_hit_pct, y = pb_valid_pct, colour = m_short, shape = ds_lbl, fill = ds_lbl),
             size = 2.4, stroke = 0.85) +
  geom_text(data = lbl_e,
            aes(x = lx, y = ly, label = txt, colour = m_short),
            family = "Arial", fontface = c("bold", rep("plain", 5)),
            size = pt(SZ_LBL), lineheight = 0.92) +
  annotate("text", x = 98.0, y = 42.5, hjust = 1, label = "Combined n = 242",
           family = "Arial", fontface = "bold", size = pt(6.2), colour = P$gray_dark) +
  annotate("text", x = 98.0, y = 36.8, hjust = 1, label = "AgroDock 78.1% vs Boltz-2 66.9%",
           family = "Arial", fontface = "plain", size = pt(6.0), colour = P$gray_dark) +
  annotate("text", x = 94.3, y = 31.2, hjust = 1, label = "P = 9.85 \u00D7 10",
           family = "Arial", fontface = "plain", size = pt(6.0), colour = P$blue_dark) +
  annotate("text", x = 94.5, y = 32.8, hjust = 0, label = "-5",
           family = "Arial", fontface = "plain", size = pt(4.6), colour = P$blue_dark) +
  scale_colour_manual(values = METHOD_COL, guide = "none") +
  scale_shape_manual(values = c("PB-Unseen-160 (n=160)" = 21, "AgroBench-Pose (n=82)" = 21)) +
  scale_fill_manual(values = c("PB-Unseen-160 (n=160)" = P$blue_dark, "AgroBench-Pose (n=82)" = "#FFFFFF")) +
  scale_x_continuous(limits = c(-3, 102), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  scale_y_continuous(limits = c(24, 106), breaks = c(30, 50, 70, 90, 100), expand = c(0, 0)) +
  labs(tag = "e", title = "Accuracy vs physical validity",
       x = "Top-1 success rate (%)", y = "PoseBusters validity (%)") +
  theme_f3(grid_x = TRUE, grid_y = TRUE) +
  theme(
    plot.tag.position = c(0.018, 0.995),
    legend.position = "bottom",
    legend.location = "plot",
    legend.key.size = unit(5.5, "pt"),
    legend.margin   = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(override.aes = list(shape = 21, size = 2.3, colour = P$blue_dark,
                                                 fill = c(P$blue_dark, "#FFFFFF"))))

# ==============================================================================
# Panel f: 3D crystal pose superpositions (1YBH and 8Y40) with projected residue and H-bond annotations
# ==============================================================================
meta3d <- fromJSON(file.path(asset_dir, "fig3_3d_meta.json"))
rst_1ybh <- load_rgba_raster(meta3d[["1ybh"]]$rgba, meta3d[["1ybh"]]$w, meta3d[["1ybh"]]$h)
rst_8y40 <- load_rgba_raster(meta3d[["8y40"]]$rgba, meta3d[["8y40"]]$w, meta3d[["8y40"]]$h)

# 1:1 physical aspect ratio constants for embedded 3D viewports
BX_L <- 0.238; BX_R <- 0.766; BY <- 0.516
RST_W <- 0.4640; RST_H <- 0.7172

to_px <- function(bx, u) bx + (u - 0.5) * RST_W
to_py <- function(by, v) by + (v - 0.5) * RST_H

# Projected callout helper based on UCSF ChimeraX screen coordinates
add_leader <- function(canvas, bx, tu, tv, lu, lv, lxu_off, lyv_off,
                       label, hjust = 0.5, vjust = 0.5,
                       col_txt = "#111111", col_line = "#475569",
                       face = "bold", size_pt = 6.0, line_lty = "solid") {
  tx <- to_px(bx, tu); ty <- to_py(BY, tv)
  lx <- to_px(bx, lu); ly <- to_py(BY, lv)
  sx <- to_px(bx, lu + lxu_off); sy <- to_py(BY, lv + lyv_off)
  canvas +
    draw_grob(grid::segmentsGrob(
      x0 = sx, y0 = sy, x1 = tx, y1 = ty,
      gp = grid::gpar(col = col_line, lwd = 0.65, lty = line_lty)
    )) +
    draw_grob(grid::pointsGrob(
      x = tx, y = ty, pch = 16, size = unit(2.1, "pt"),
      gp = grid::gpar(col = col_line)
    )) +
    draw_label(
      label, x = lx, y = ly, hjust = hjust, vjust = vjust,
      fontfamily = "Arial", fontface = face, size = size_pt,
      colour = col_txt, lineheight = 0.92
    )
}

COL_TEAL   <- "#168A7B"
COL_GOLD   <- "#E89D32"
COL_LILAC  <- "#8C77B5"
COL_LILAC_TXT <- "#6A5596"
COL_HB     <- "#1F5A7A"

p_f <- cowplot::ggdraw() +
  draw_grob(grid::rectGrob(gp = grid::gpar(fill = "#FFFFFF", col = NA))) +
  # Two 1:1 3D structural viewports separated by a vertical hairline
  draw_grob(grid::rasterGrob(rst_1ybh, x = BX_L, y = BY, width = RST_W, height = RST_H, interpolate = TRUE)) +
  draw_grob(grid::rasterGrob(rst_8y40, x = BX_R, y = BY, width = RST_W, height = RST_H, interpolate = TRUE)) +
  draw_grob(grid::segmentsGrob(x0 = 0.501, x1 = 0.501, y0 = 0.16, y1 = 0.89,
                               gp = grid::gpar(col = P$gray_line, lwd = 0.65))) +
  # Panel tag and title aligned with Panel e
  draw_label("f", x = 0.014, y = 0.998, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label("Representative 3D crystal superpositions", x = 0.055, y = 0.997, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 8.0, colour = "#111111") +
  # Complex subtitles with agrochemical names
  draw_label("ALS\u2013FAD + Chlorimuron-ethyl (1YBH)", x = BX_L, y = 0.895, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "bold", size = 6.6, colour = P$gray_dark) +
  draw_label("RyR + Chlorantraniliprole (8Y40)", x = BX_R, y = 0.895, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "bold", size = 6.6, colour = P$gray_dark)

# Left viewport: 1YBH projected callouts
a1 <- meta3d[["1ybh"]]$proj$anchors
h1 <- meta3d[["1ybh"]]$proj$hbonds
p_f <- add_leader(p_f, BX_L, a1$FAD$uv[1], a1$FAD$uv[2], 0.04, 0.91, 0.14, -0.04,
                  "FAD (3.6 \u00C5)", hjust = 0, vjust = 0.5, col_txt = COL_LILAC_TXT, col_line = COL_LILAC_TXT, size_pt = 5.9)
p_f <- add_leader(p_f, BX_L, a1$Arg377$uv[1], a1$Arg377$uv[2], 0.04, 0.67, 0.17, -0.02,
                  "Arg377", hjust = 0, vjust = 0.5, size_pt = 6.0)
p_f <- add_leader(p_f, BX_L, h1$hb_arg$uv[1], h1$hb_arg$uv[2], 0.04, 0.49, 0.15, 0.00,
                  sprintf("H-bond\n(%.1f \u00C5)", h1$hb_arg$dist_A), hjust = 0, vjust = 0.5,
                  col_txt = COL_HB, col_line = COL_HB, face = "plain", size_pt = 5.6, line_lty = "dashed")
p_f <- add_leader(p_f, BX_L, a1$Trp574$uv[1], a1$Trp574$uv[2], 0.09, 0.12, 0.14, 0.02,
                  "Trp574", hjust = 0, vjust = 0.5, size_pt = 6.0)
p_f <- add_leader(p_f, BX_L, a1$Met570$uv[1], a1$Met570$uv[2], 0.96, 0.57, -0.06, -0.03,
                  "Met570", hjust = 1, vjust = 0.5, size_pt = 6.0)

# Right viewport: 8Y40 projected callouts
a2 <- meta3d[["8y40"]]$proj$anchors
h2 <- meta3d[["8y40"]]$proj$hbonds
p_f <- add_leader(p_f, BX_R, a2$Met4657$uv[1], a2$Met4657$uv[2], 0.19, 0.86, 0.02, -0.04,
                  "Met4657", hjust = 0.5, vjust = 0.5, size_pt = 5.9)
p_f <- add_leader(p_f, BX_R, a2$Lys4563$uv[1], a2$Lys4563$uv[2], 0.03, 0.50, 0.18, 0.01,
                  sprintf("Lys4563\n(%.1f \u00C5)", h2$hb_lys$dist_A), hjust = 0, vjust = 0.5,
                  col_txt = COL_HB, col_line = COL_HB, size_pt = 5.6)
p_f <- add_leader(p_f, BX_R, a2$Tyr4791$uv[1], a2$Tyr4791$uv[2], 0.09, 0.10, 0.13, 0.03,
                  "Tyr4791", hjust = 0, vjust = 0.5, size_pt = 5.9)
p_f <- add_leader(p_f, BX_R, a2$Asp4815$uv[1], a2$Asp4815$uv[2], 0.58, 0.10, -0.02, 0.04,
                  sprintf("Asp4815 (%.1f \u00C5)", h2$hb_asp$dist_A), hjust = 0.5, vjust = 0.5,
                  col_txt = COL_HB, col_line = COL_HB, size_pt = 5.7)
p_f <- add_leader(p_f, BX_R, a2$Glu4819$uv[1], a2$Glu4819$uv[2], 0.94, 0.57, -0.05, -0.04,
                  "Glu4819", hjust = 1, vjust = 0.5, size_pt = 5.9)
p_f <- add_leader(p_f, BX_R, a2$Tyr4564$uv[1], a2$Tyr4564$uv[2], 0.94, 0.87, -0.07, -0.03,
                  "Tyr4564", hjust = 1, vjust = 0.5, size_pt = 5.9)

p_f <- p_f +
  # Bottom RMSD comparison strip
  draw_label("AgroDock 0.67 \u00C5", x = 0.008, y = 0.122, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 5.9, colour = COL_TEAL) +
  draw_label("| GNINA 18.9 \u00B7 Vina 17.1 \u00C5", x = 0.192, y = 0.122, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "plain", size = 5.9, colour = P$red_alert) +
  draw_label("| Boltz-2 55.1 \u00B7 DiffDock 24.1 \u00C5", x = 0.998, y = 0.122, hjust = 1, vjust = 1,
             fontfamily = "Arial", fontface = "plain", size = 5.9, colour = P$red_alert) +
  draw_label("AgroDock 0.83 \u00C5", x = 0.534, y = 0.122, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 5.9, colour = COL_TEAL) +
  # Four-item bottom color legend
  draw_grob(grid::segmentsGrob(x0 = 0.060, x1 = 0.088, y0 = 0.042, y1 = 0.042,
                               gp = grid::gpar(col = COL_GOLD, lwd = 3.4))) +
  draw_label("Crystal pose", x = 0.096, y = 0.042, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.2, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.275, x1 = 0.303, y0 = 0.042, y1 = 0.042,
                               gp = grid::gpar(col = COL_TEAL, lwd = 3.4))) +
  draw_label("AgroDock top-1", x = 0.311, y = 0.042, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.2, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.518, x1 = 0.546, y0 = 0.042, y1 = 0.042,
                               gp = grid::gpar(col = COL_LILAC, lwd = 2.8))) +
  draw_label("FAD cofactor", x = 0.554, y = 0.042, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.2, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.745, x1 = 0.773, y0 = 0.042, y1 = 0.042,
                               gp = grid::gpar(col = COL_HB, lwd = 1.6, lty = "dashed"))) +
  draw_label("H-bond (\u00C5)", x = 0.781, y = 0.042, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.2, colour = "#1F2937") +
  theme(plot.margin = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"))

# ==============================================================================
# Assemble panels by row (183 x 188 mm, 600 dpi)
row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(1.18, 0.94), align = "h", axis = "tb")
row2_panels <- cowplot::plot_grid(p_c_noleg, p_d, nrow = 1, rel_widths = c(1.02, 1.00), align = "h", axis = "tb")
row2 <- cowplot::plot_grid(row2_panels, leg_row2, ncol = 1, rel_heights = c(1.0, 0.10))
row3 <- cowplot::plot_grid(p_e, p_f, nrow = 1, rel_widths = c(0.86, 1.26))

fig3 <- cowplot::plot_grid(row1, row2, row3, ncol = 1, rel_heights = c(0.96, 0.82, 1.08))

save_pub(fig3, out_base, w_mm = 183, h_mm = 188, dpi = 600)
