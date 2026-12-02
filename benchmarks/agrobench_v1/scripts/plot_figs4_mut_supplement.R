#!/usr/bin/env Rscript
# Fig. S4: Supplementary AgroBench-Mut cohort slopes, dual-axis decoupling, target breakdowns, and 3D resistance structures.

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
out_base  <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS4_mut_resistance_supplement")
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

P <- PAL_UNIFIED

theme_s4 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.0155, left_pt = PANEL_MARGIN_PT[["l"]],
                     right_pt = PANEL_MARGIN_PT[["r"]], bot_pt = PANEL_MARGIN_PT[["b"]], title_l_pt = 13.0) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.title.position = "plot",
      plot.tag.position   = c(tag_x, 0.995),
      plot.tag            = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
      plot.title          = element_text(family = "Arial", face = "bold", size = 8.0,
                                         colour = "#111111", hjust = 0,
                                         margin = margin(t = 0, l = title_l_pt, b = 2.0, unit = "pt")),
      axis.title.x        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.title.y        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.text.x         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      axis.text.y         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      strip.text          = element_text(family = "Arial", face = "plain", size = 7.0,
                                         colour = "#111111", margin = margin(t = 3.5, b = 2.0, unit = "pt")),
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
# Panel a: Generalization trajectory across Dev (100), Hard-Neg (48), and Unseen (116) splits
# ==============================================================================
df_a <- read.csv(file.path(src_dir, "fig4_panel_b_cohorts.csv"), stringsAsFactors = FALSE)
keep_m <- c("agrodock", "boltz2_aff", "autodock_vina_so", "gnina_cnnaffinity", "gnina_vinardo", "esm2_650m")
m_map <- c(
  "agrodock"          = "AgroDock",
  "boltz2_aff"        = "Boltz-2\u2020",
  "autodock_vina_so"  = "Vina-SO*",
  "gnina_cnnaffinity" = "CNNaffinity",
  "gnina_vinardo"     = "Vinardo",
  "esm2_650m"         = "ESM-2"
)
M_COL <- c(
  "AgroDock"    = P$blue_dark,
  "Boltz-2\u2020" = P$amber_dark,
  "Vina-SO*"    = P$red_alert,
  "CNNaffinity" = P$blue_mid,
  "Vinardo"     = "#89A7C2",
  "ESM-2"       = P$gray_mid
)
M_SHP <- c("AgroDock" = 21, "Boltz-2\u2020" = 23, "Vina-SO*" = 21, "CNNaffinity" = 17, "Vinardo" = 15, "ESM-2" = 1)
M_LTY <- c("AgroDock" = "solid", "Boltz-2\u2020" = "solid", "Vina-SO*" = "solid",
           "CNNaffinity" = "dashed", "Vinardo" = "dotted", "ESM-2" = "dashed")

df_a <- df_a[df_a$method %in% keep_m & df_a$cohort %in% c("dev_100", "test_seen_hard_neg_48", "test_unseen_targets_116"), ]
df_a$m_short <- factor(m_map[df_a$method], levels = names(M_COL))
df_a$c_lbl <- factor(
  ifelse(df_a$cohort == "dev_100", "Dev (100)",
  ifelse(df_a$cohort == "test_seen_hard_neg_48", "Hard-Neg (48)", "Unseen (116)")),
  levels = c("Dev (100)", "Hard-Neg (48)", "Unseen (116)")
)
df_a$is_main <- df_a$m_short %in% c("AgroDock", "Boltz-2\u2020", "Vina-SO*")
df_a$lsize   <- ifelse(df_a$m_short == "AgroDock", 1.25, ifelse(df_a$is_main, 0.85, 0.50))
df_a$psize   <- ifelse(df_a$m_short == "AgroDock", 2.7,  ifelse(df_a$is_main, 2.3,  1.6))

df_a_bg   <- df_a[!df_a$is_main, ]
df_a_main <- df_a[df_a$is_main, ]

p_a <- ggplot(df_a, aes(x = c_lbl, y = roc_auc, group = m_short, colour = m_short)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0.44, ymax = 0.50, fill = "#FAF0F0", colour = NA) +
  geom_hline(yintercept = 0.50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.40) +
  # Background dashed trajectories
  geom_line(data = df_a_bg, aes(linetype = m_short), linewidth = 0.52, alpha = 0.72) +
  geom_point(data = df_a_bg, aes(shape = m_short), size = 1.65, alpha = 0.80) +
  # Primary solid trajectories with outlined markers
  geom_line(data = df_a_main, aes(linewidth = lsize, linetype = m_short)) +
  geom_point(data = df_a_main, aes(shape = m_short, fill = m_short, size = psize),
             colour = "#FFFFFF", stroke = 0.55, show.legend = FALSE) +
  scale_linewidth_identity() +
  scale_size_identity() +
  scale_colour_manual(values = M_COL, breaks = names(M_COL), name = NULL) +
  scale_fill_manual(values = M_COL, breaks = names(M_COL), guide = "none") +
  scale_shape_manual(values = M_SHP, breaks = names(M_COL), name = NULL) +
  scale_linetype_manual(values = M_LTY, breaks = names(M_COL), name = NULL) +
  scale_x_discrete(expand = expansion(add = c(0.24, 0.96))) +
  scale_y_continuous(limits = c(0.44, 0.84), breaks = c(0.5, 0.6, 0.7, 0.8), expand = c(0, 0)) +
  # Direct endpoint labels for unseen split
  annotate("text", x = 3.10, y = 0.684, label = "AgroDock 0.679", hjust = 0, vjust = 0.5,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 3.10, y = 0.598, label = "Boltz-2\u2020 0.596", hjust = 0, vjust = 0.5,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  annotate("text", x = 3.10, y = 0.535, label = "Vina-SO* 0.537", hjust = 0, vjust = 0.5,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert) +
  annotate("text", x = 0.62, y = 0.468, label = "Random", hjust = 0, vjust = 0.5,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_mid) +
  labs(tag = "a", title = "Cohort generalization (Dev to Unseen)",
       x = NULL, y = "ROC-AUC") +
  theme_s4(grid_y = TRUE) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(10, "pt"),
    legend.spacing.x = unit(3, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(
    colour = guide_legend(
      nrow = 2, byrow = TRUE,
      override.aes = list(
        shape     = unname(M_SHP),
        fill      = unname(M_COL),
        colour    = unname(M_COL),
        linetype  = unname(M_LTY),
        linewidth = c(1.05, 0.80, 0.80, 0.52, 0.52, 0.52),
        size      = c(2.2, 2.0, 2.0, 1.65, 1.65, 1.65),
        stroke    = 0.45,
        alpha     = 1
      )
    ),
    shape    = "none",
    linetype = "none"
  )

# ==============================================================================
# Panel b: Orthogonal dual-axis ablation across Dev, Unseen, and Hard-Neg splits
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "figs4_panel_b_dual_axis.csv"), stringsAsFactors = FALSE)
cohort_expr_map <- c(
  "Test (n = 164)" = 'paste("Test (", italic("n"), " = 164)")',
  "All (n = 264)"  = 'paste("All (", italic("n"), " = 264)")'
)
df_b$cohort_f <- factor(cohort_expr_map[df_b$cohort], levels = unname(cohort_expr_map))
df_b$sc_f <- factor(df_b$site_class,
                    levels = c("all", "direct_pocket", "second_shell", "allosteric_distal"),
                    labels = c("Overall", "Direct", "2nd shell", "Distal"))
df_b$ax_f <- factor(df_b$axis,
                    levels = c("AgroDock (Dual-axis)", "Binding axis only", "Catalytic/Evo axis only", "ESM-2 650M"))
AX_COL <- c(
  "AgroDock (Dual-axis)"    = P$blue_dark,
  "Binding axis only"       = P$blue_pale,
  "Catalytic/Evo axis only" = P$amber_pale,
  "ESM-2 650M"              = P$gray_mid
)

df_b_lbl <- df_b[df_b$axis == "AgroDock (Dual-axis)" |
                   (df_b$site_class == "allosteric_distal" & df_b$axis == "Binding axis only"), ]
df_b_lbl$lbl_y <- pmax(df_b_lbl$roc_auc + 0.022, 0.525)

p_b <- ggplot(df_b, aes(x = sc_f, y = roc_auc, fill = ax_f)) +
  geom_hline(yintercept = 0.50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_col(position = position_dodge(width = 0.76), width = 0.62, colour = NA) +
  geom_text(data = df_b_lbl,
            aes(label = sprintf("%.2f", roc_auc), y = lbl_y),
            position = position_dodge(width = 0.76), angle = 90, hjust = 0, vjust = 0.5,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  facet_wrap(~cohort_f, nrow = 1, labeller = label_parsed) +
  scale_fill_manual(values = AX_COL, name = NULL) +
  scale_y_continuous(limits = c(0, 1.12), breaks = c(0, 0.25, 0.50, 0.75, 1.00), expand = c(0, 0)) +
  labs(tag = "b", title = "Dual-axis complementarity across depth",
       x = NULL, y = "ROC-AUC") +
  theme_s4(grid_y = TRUE, tag_x = 0.0155) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(7, "pt"),
    legend.spacing.x = unit(3, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt"),
    axis.text.x      = element_text(angle = 20, hjust = 1, vjust = 1, size = 7.0)
  ) +
  guides(fill = guide_legend(nrow = 2))

# ==============================================================================
# Panel c: Unseen insecticide family breakdown across six targets (n = 74)
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "figs4_panel_c_insecticide_targets.csv"), stringsAsFactors = FALSE)
tgt_lbl_map <- c(
  "3E RyR (n=14)"       = "RyR (14)",
  "3E AgAChE (n=12)"    = "AgAChE (12)",
  "3E VGSC (n=8)"       = "VGSC (8)",
  "3E DmAChE (n=16)"    = "DmAChE (16)",
  "3E GABA-Rdl (n=8)"   = "GABA-Rdl (8)",
  "3E nAChR (n=16)"     = "nAChR (16)"
)
df_c$tlbl <- factor(tgt_lbl_map[df_c$section_label],
                    levels = rev(c("RyR (14)", "AgAChE (12)", "VGSC (8)", "DmAChE (16)", "GABA-Rdl (8)", "nAChR (16)")))
c_m_map <- c(
  "agrodock"          = "AgroDock",
  "gnina_cnnaffinity" = "CNNaffinity",
  "gnina_vinardo"     = "Vinardo",
  "boltz2_aff"        = "Boltz-2\u2020",
  "esm2_650m"         = "ESM-2"
)
df_c <- df_c[df_c$method %in% names(c_m_map), ]
df_c$mlbl <- factor(c_m_map[df_c$method], levels = c("AgroDock", "CNNaffinity", "Vinardo", "Boltz-2\u2020", "ESM-2"))

M_COL_C <- c(
  "AgroDock"    = P$blue_dark,
  "CNNaffinity" = P$blue_mid,
  "Vinardo"     = "#89A7C2",
  "Boltz-2\u2020" = P$amber_dark,
  "ESM-2"       = P$gray_mid
)

p_c <- ggplot(df_c, aes(x = roc_auc, y = tlbl, fill = mlbl)) +
  geom_vline(xintercept = 0.50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, colour = NA) +
  scale_fill_manual(values = M_COL_C, name = NULL) +
  scale_x_continuous(limits = c(0, 1.06), breaks = c(0, 0.25, 0.50, 0.75, 1.00), expand = c(0, 0)) +
  labs(tag = "c",
       title = expression(paste(bold("3E unseen insecticide targets ("), bolditalic("n"), bold(" = 74)"))),
       x = "ROC-AUC", y = NULL) +
  theme_s4(grid_x = TRUE, tag_x = 0.0155) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(7, "pt"),
    legend.spacing.x = unit(3, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 2))

# ==============================================================================
# Panel d: Quantitative log10(RF) Spearman correlation across eight methods
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "fig4_panel_e_quant_methods.csv"), stringsAsFactors = FALSE)
ord_d <- df_d[df_d$subset == "Test-only (n = 122)", ]
ord_d <- ord_d[order(ord_d$spearman_rho, decreasing = TRUE), ]
df_d$mlbl <- factor(df_d$method_label, levels = rev(ord_d$method_label))
df_d$sub_f <- factor(df_d$subset, levels = c("Test-only (n = 122)", "All (n = 178)"))

SPLIT_S4D_LABS <- c(
  "All (n = 178)"       = expression(paste("All (", italic("n"), " = 178)")),
  "Test-only (n = 122)" = expression(paste("Test-only (", italic("n"), " = 122)"))
)

p_d <- ggplot(df_d, aes(x = spearman_rho, y = mlbl, fill = sub_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.58, colour = NA) +
  geom_text(aes(x = spearman_rho + 0.012,
                label = sprintf("%.3f", floor(spearman_rho * 1000 + 0.5 + 1e-12) / 1000)),
            position = position_dodge(width = 0.78), hjust = 0,
            family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  scale_fill_manual(values = c("All (n = 178)" = P$blue_pale, "Test-only (n = 122)" = P$blue_dark),
                    breaks = names(SPLIT_S4D_LABS),
                    labels = SPLIT_S4D_LABS,
                    name = NULL) +
  scale_x_continuous(limits = c(0, 0.72), breaks = c(0, 0.2, 0.4, 0.6), expand = c(0, 0)) +
  labs(tag = "d",
       title = expression(paste(bold("Quantitative log10(RF) Spearman "), bolditalic("\u03C1"))),
       x = expression(paste("Spearman ", italic("\u03C1"))),
       y = NULL) +
  theme_s4(grid_x = TRUE, tag_x = 0.0155) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(7, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1))

# ==============================================================================
# Panel e: Cross-resistance reversal across 12 target families (99 pairs)
# ==============================================================================
df_e <- read.csv(file.path(src_dir, "figs4_panel_e_flips_by_target.csv"), stringsAsFactors = FALSE)
df_e$tlbl <- sprintf("%s (%d)", df_e$target_label, df_e$n_pairs)
df_e$tlbl <- factor(df_e$tlbl, levels = rev(df_e$tlbl))
df_e$bcol <- ifelse(df_e$agro_acc_pct >= 65, P$blue_dark,
             ifelse(df_e$agro_acc_pct >= 50, P$blue_pale, P$red_wash))
df_e$win_txt <- sprintf("%d/%d (%.0f%%)", df_e$agro_wins, df_e$n_pairs, df_e$agro_acc_pct)

p_e <- ggplot(df_e, aes(x = agro_acc_pct, y = tlbl, fill = bcol)) +
  geom_vline(xintercept = 50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_col(width = 0.64, colour = NA) +
  geom_text(aes(x = agro_acc_pct + 2.5, label = win_txt),
            hjust = 0, family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  scale_fill_identity() +
  scale_x_continuous(limits = c(0, 146), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  labs(tag = "e", title = "99 specificity-flip pairs by target",
       x = "AgroDock flip accuracy (%)", y = NULL) +
  theme_s4(grid_x = TRUE, tag_x = 0.0155)
  # Align panel tag horizontally with rows 1 and 2

# ==============================================================================
# Panel f: UCSF ChimeraX 3D mutant resistance and resistance-breaking overlays
# ==============================================================================
meta3d <- fromJSON(file.path(asset_dir, "figs4_3d_meta.json"))
rst_cytb <- load_rgba_raster(meta3d$cytb_g143a$rgba, meta3d$cytb_g143a$w, meta3d$cytb_g143a$h)
rst_ryr  <- load_rgba_raster(meta3d$ryr_g4946e$rgba,  meta3d$ryr_g4946e$w,  meta3d$ryr_g4946e$h)

BX_L <- 0.262; BX_R <- 0.772; BY <- 0.518
RST_W <- 0.4050; RST_H <- 0.6342

to_px <- function(bx, u) bx + (u - 0.5) * RST_W
to_py <- function(by, v) by + (v - 0.5) * RST_H

add_leader <- function(canvas, bx, tu, tv, lu, lv, lxu_off, lyv_off,
                       label, hjust = 0.5, vjust = 0.5,
                       col_txt = "#111111", col_line = "#475569",
                       face = "plain", size_pt = 6.5, line_lty = "solid") {
  tx <- to_px(bx, tu); ty <- to_py(BY, tv)
  lx <- to_px(bx, lu); ly <- to_py(BY, lv)
  sx <- to_px(bx, lu + lxu_off); sy <- to_py(BY, lv + lyv_off)
  canvas +
    draw_grob(grid::segmentsGrob(x0 = sx, y0 = sy, x1 = tx, y1 = ty,
                                 gp = grid::gpar(col = col_line, lwd = 0.62, lty = line_lty))) +
    draw_grob(grid::pointsGrob(x = tx, y = ty, pch = 16, size = unit(1.9, "pt"),
                               gp = grid::gpar(col = col_line))) +
    draw_label(label, x = lx, y = ly, hjust = hjust, vjust = vjust,
               fontfamily = "Arial", fontface = face, size = size_pt,
               colour = col_txt, lineheight = 0.92)
}

COL_TEAL <- "#168A7B"
COL_GOLD <- "#E89D32"
COL_MUT  <- "#B83539"

p_f <- cowplot::ggdraw() +
  draw_grob(grid::rectGrob(gp = grid::gpar(fill = "#FFFFFF", col = NA))) +
  draw_grob(grid::rasterGrob(rst_cytb, x = BX_L, y = BY, width = RST_W, height = RST_H, interpolate = TRUE)) +
  draw_grob(grid::rasterGrob(rst_ryr,  x = BX_R, y = BY, width = RST_W, height = RST_H, interpolate = TRUE)) +
  draw_grob(grid::segmentsGrob(x0 = 0.506, x1 = 0.506, y0 = 0.16, y1 = 0.89,
                               gp = grid::gpar(col = P$gray_line, lwd = 0.65))) +
  draw_label("f", x = 0.0155, y = 0.996, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label("3D mutant steric clash and counter-resistance escape", x = 0.056, y = 0.995, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 8.0, colour = "#111111") +
  draw_label("Cytb G143A: Azox. vs Metyl.", x = BX_L, y = 0.892, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$gray_dark) +
  draw_label("RyR G4946E: Chlorantran.", x = BX_R, y = 0.892, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$gray_dark)

a1 <- meta3d$cytb_g143a$proj$anchors
d1 <- meta3d$cytb_g143a$proj$dists
p_f <- add_leader(p_f, BX_L, a1$Ala143$uv[1], a1$Ala143$uv[2], -0.09, 0.45, 0.16, 0.00,
                  "Ala143\n(G143A)", hjust = 0, vjust = 0.5, col_txt = COL_MUT, col_line = COL_MUT)
p_f <- add_leader(p_f, BX_L, d1$clash_res$uv[1], d1$clash_res$uv[2], -0.09, 0.74, 0.18, -0.03,
                  sprintf("Azox. clash\n%.2f \u00C5", d1$clash_res$dist_A), hjust = 0, vjust = 0.5,
                  col_txt = COL_MUT, col_line = COL_MUT, line_lty = "dashed")
p_f <- add_leader(p_f, BX_L, d1$clear_sens$uv[1], d1$clear_sens$uv[2], -0.09, 0.10, 0.18, 0.03,
                  sprintf("Metyl. clear\n%.2f \u00C5", d1$clear_sens$dist_A), hjust = 0, vjust = 0.5,
                  col_txt = P$blue_dark, col_line = P$blue_dark, line_lty = "dashed")
p_f <- add_leader(p_f, BX_L, a1$Tyr280$uv[1], a1$Tyr280$uv[2], -0.02, 0.92, 0.14, -0.02,
                  "Tyr280", hjust = 0, vjust = 0.5)
p_f <- add_leader(p_f, BX_L, a1$Tyr275$uv[1], a1$Tyr275$uv[2], 1.07, 0.56, -0.10, -0.01,
                  "Tyr275", hjust = 1, vjust = 0.5)
p_f <- add_leader(p_f, BX_L, a1$Glu273$uv[1], a1$Glu273$uv[2], 1.07, 0.22, -0.10, 0.03,
                  "Glu273", hjust = 1, vjust = 0.5)

a2 <- meta3d$ryr_g4946e$proj$anchors
d2 <- meta3d$ryr_g4946e$proj$dists
p_f <- add_leader(p_f, BX_R, a2$Glu4819$uv[1], a2$Glu4819$uv[2], 1.04, 0.80, -0.09, -0.04,
                  "Glu4819\n(G4946E)", hjust = 1, vjust = 0.5, col_txt = COL_MUT, col_line = COL_MUT)
p_f <- add_leader(p_f, BX_R, d2$clash_mut$uv[1], d2$clash_mut$uv[2], -0.04, 0.80, 0.17, -0.04,
                  sprintf("Clash\n%.2f \u00C5", d2$clash_mut$dist_A), hjust = 0, vjust = 0.5,
                  col_txt = COL_MUT, col_line = COL_MUT, line_lty = "dashed")
p_f <- add_leader(p_f, BX_R, a2$Tyr4791$uv[1], a2$Tyr4791$uv[2], 1.05, 0.56, -0.09, -0.01,
                  "Tyr4791", hjust = 1, vjust = 0.5)
p_f <- add_leader(p_f, BX_R, a2$Arg4563$uv[1], a2$Arg4563$uv[2], 1.05, 0.25, -0.09, 0.03,
                  "Arg4563", hjust = 1, vjust = 0.5)
p_f <- add_leader(p_f, BX_R, a2$Asp4815$uv[1], a2$Asp4815$uv[2], -0.08, 0.43, 0.16, 0.01,
                  "Asp4815", hjust = 0, vjust = 0.5)

p_f <- p_f +
  draw_label("AgroDock 0.73 vs 0.13", x = BX_L, y = 0.125, hjust = 0.5, vjust = 1,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$blue_dark) +
  draw_label("AgroDock 1.54 (Unseen)", x = BX_R, y = 0.125, hjust = 0.5, vjust = 1,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$blue_dark) +
  draw_grob(grid::segmentsGrob(x0 = 0.05, x1 = 0.08, y0 = 0.045, y1 = 0.045,
                               gp = grid::gpar(col = COL_MUT, lwd = 3.2))) +
  draw_label("Mutant", x = 0.088, y = 0.045, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.30, x1 = 0.33, y0 = 0.045, y1 = 0.045,
                               gp = grid::gpar(col = COL_GOLD, lwd = 3.2))) +
  draw_label("Resistant ligand", x = 0.338, y = 0.045, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.65, x1 = 0.68, y0 = 0.045, y1 = 0.045,
                               gp = grid::gpar(col = COL_TEAL, lwd = 3.2))) +
  draw_label("Sensitive / Pose", x = 0.688, y = 0.045, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  theme(plot.margin = margin(t = PANEL_MARGIN_PT[["t"]], r = 2.0,
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"))

# ==============================================================================
# Assemble rows and export (183 x 208 mm, 600 dpi)
# ==============================================================================
row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(0.49, 0.51))
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(0.49, 0.51))
row3 <- cowplot::plot_grid(p_e, p_f, nrow = 1, rel_widths = c(0.42, 0.58))

figs4 <- cowplot::plot_grid(row1, row2, row3, ncol = 1, rel_heights = c(0.96, 0.92, 1.00))
save_pub(figs4, out_base, w_mm = 183, h_mm = 208, dpi = 600)
message("Saved Fig. S4 -> ", out_base)
