#!/usr/bin/env Rscript
# Fig. S5: Per-pair AgroBench-Mech heatmaps, reaction phase space, metabolic gating, and 3D structural views.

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
out_base  <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS5_mech_pillars_supplement")
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

P <- PAL_UNIFIED

theme_s5 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.015,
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

M_COLS_HM <- c("AgroDock", "CNNaff", "Vinardo", "Vina", "InterF.")
M_SRC_MAP <- c("AgroDock" = "AgroDock", "CNNaffinity" = "CNNaff", "Vinardo" = "Vinardo",
               "Vina" = "Vina", "InterFormer" = "InterF.")

# ==============================================================================
# Panel a: Mech-1 cross-species selectivity matrix (18 pairs x 5 methods)
# ==============================================================================
df_a_raw <- read.csv(file.path(src_dir, "fig5_m1_selectivity_18.csv"), stringsAsFactors = FALSE)
a_pos <- df_a_raw[df_a_raw$y_target_pref == 1, ]
a_neg <- df_a_raw[df_a_raw$y_target_pref == 0, ]
a_ord <- rbind(a_pos[order(a_pos$AgroDock, decreasing = TRUE), ],
               a_neg[order(a_neg$AgroDock, decreasing = TRUE), ])

df_a_long <- do.call(rbind, lapply(names(M_SRC_MAP), function(src_col) {
  data.frame(
    label  = a_ord$label,
    method = M_SRC_MAP[[src_col]],
    val    = a_ord[[src_col]],
    stringsAsFactors = FALSE
  )
}))
df_a_long$fill_v <- pmax(-3.0, pmin(5.0, df_a_long$val))
df_a_long$lbl_f  <- factor(df_a_long$label, levels = rev(a_ord$label))
df_a_long$m_f    <- factor(df_a_long$method, levels = M_COLS_HM)
df_a_long$txt    <- sprintf("%.1f", df_a_long$val)
df_a_long$tcol   <- ifelse(df_a_long$fill_v >= 2.8 | df_a_long$fill_v <= -2.4, "#FFFFFF", "#111827")

p_a <- ggplot(df_a_long, aes(x = m_f, y = lbl_f, fill = fill_v)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.50) +
  geom_hline(yintercept = 6.5, colour = P$gray_dark, linewidth = 0.45) +
  geom_text(aes(label = txt, colour = tcol), family = "Arial", fontface = "plain", size = pt(6.5)) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c("#B23A3E", "#F3C4C6", "#F7F8FA", "#B6CDE2", P$blue_dark),
    values  = scales::rescale(c(-3.0, -1.2, 0.0, 2.2, 5.0)),
    limits  = c(-3.0, 5.0),
    breaks  = c(-2, 0, 2, 4),
    name    = "Margin"
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(tag = "a",
       title = expression(paste(bold("Mech-1: 5-method selectivity matrix ("), bolditalic("n"), bold(" = 18)"))),
       x = NULL, y = NULL) +
  theme_s5(tag_x = 0.015, right_pt = 4.0) +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    axis.text.x       = element_text(angle = 26, hjust = 1, vjust = 1, size = 7.0),
    legend.position   = "bottom",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.key.width  = unit(14, "pt"),
    legend.key.height = unit(4.2, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt")
  )

# ==============================================================================
# Panel b: Mech-2 pH microstate and stereoselectivity matrix (18 pairs x 5 methods)
# ==============================================================================
df_b_raw <- read.csv(file.path(src_dir, "fig5_m2_microstate_stereo_18.csv"), stringsAsFactors = FALSE)
b_micro <- df_b_raw[df_b_raw$subtype == "microstate_protonation", ]
b_stereo <- df_b_raw[df_b_raw$subtype == "stereoisomer_pair", ]
b_ord <- rbind(b_micro[order(b_micro$AgroDock, decreasing = TRUE), ],
               b_stereo[order(b_stereo$AgroDock, decreasing = TRUE), ])

df_b_long <- do.call(rbind, lapply(names(M_SRC_MAP), function(src_col) {
  data.frame(
    label  = b_ord$label,
    method = M_SRC_MAP[[src_col]],
    val    = b_ord[[src_col]],
    stringsAsFactors = FALSE
  )
}))
df_b_long$fill_v <- pmax(-2.5, pmin(3.0, df_b_long$val))
df_b_long$lbl_f  <- factor(df_b_long$label, levels = rev(b_ord$label))
df_b_long$m_f    <- factor(df_b_long$method, levels = M_COLS_HM)
df_b_long$txt    <- sprintf("%.1f", df_b_long$val)
df_b_long$tcol   <- ifelse(df_b_long$fill_v >= 1.9 | df_b_long$fill_v <= -1.9, "#FFFFFF", "#111827")

p_b <- ggplot(df_b_long, aes(x = m_f, y = lbl_f, fill = fill_v)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.50) +
  geom_hline(yintercept = 10.5, colour = P$gray_dark, linewidth = 0.45) +
  geom_text(aes(label = txt, colour = tcol), family = "Arial", fontface = "plain", size = pt(6.5)) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c("#B23A3E", "#F3C4C6", "#F7F8FA", "#B6CDE2", P$blue_dark),
    values  = scales::rescale(c(-2.5, -0.9, 0.0, 1.4, 3.0)),
    limits  = c(-2.5, 3.0),
    breaks  = c(-2, 0, 1.5, 3.0),
    name    = "Active margin"
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(tag = "b",
       title = expression(paste(bold("Mech-2: Microstate & chiral matrix ("), bolditalic("n"), bold(" = 18)"))),
       x = NULL, y = NULL) +
  theme_s5(tag_x = 0.015, left_pt = 4.0, right_pt = 9.0) +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    axis.text.x       = element_text(angle = 26, hjust = 1, vjust = 1, size = 7.0),
    legend.position   = "bottom",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.key.width  = unit(14, "pt"),
    legend.key.height = unit(4.2, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt")
  )

# ==============================================================================
# Panel c: Mech-3 covalent near-attack distance vs. non-covalent baseline scores
# ==============================================================================
df_c_raw <- read.csv(file.path(src_dir, "fig5_m3_covalent_nac_16.csv"), stringsAsFactors = FALSE)
m3_bases <- c("Vina", "Vinardo", "CNNaffinity", "InterFormer")
df_c <- do.call(rbind, lapply(m3_bases, function(bm) {
  data.frame(
    method    = bm,
    group_lbl = df_c_raw$group_lbl,
    score     = df_c_raw[[bm]],
    stringsAsFactors = FALSE
  )
}))
df_c$method_f <- factor(df_c$method, levels = m3_bases)
df_c$grp_f    <- factor(df_c$group_lbl, levels = c("Covalent (n = 10)", "Non-cov ctrl (n = 6)"))

AUC_C_LBL <- data.frame(
  method_f = factor(m3_bases, levels = m3_bases),
  lbl      = c("AUC 0.317", "AUC 0.267", "AUC 0.200", "AUC 0.400"),
  y        = 1.65
)
M3S_LABS <- c(
  "Covalent (n = 10)"    = expression(paste("Covalent (", italic("n"), " = 10)")),
  "Non-cov ctrl (n = 6)" = expression(paste("Non-cov ctrl (", italic("n"), " = 6)"))
)

p_c <- ggplot(df_c, aes(x = method_f, y = score, fill = grp_f)) +
  geom_boxplot(position = position_dodge(width = 0.72), width = 0.56, outlier.shape = NA,
               colour = "#1F2937", linewidth = 0.38, alpha = 0.85, key_glyph = "rect") +
  geom_point(aes(colour = grp_f),
             position = position_jitterdodge(jitter.width = 0.10, dodge.width = 0.72, seed = 42),
             size = 1.65, stroke = 0, show.legend = FALSE) +
  geom_text(data = AUC_C_LBL, aes(x = method_f, y = y, label = lbl),
            inherit.aes = FALSE, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$red_alert) +
  scale_fill_manual(values = c("Covalent (n = 10)" = P$blue_pale, "Non-cov ctrl (n = 6)" = P$amber_pale),
                    breaks = names(M3S_LABS), labels = M3S_LABS, name = NULL) +
  scale_colour_manual(values = c("Covalent (n = 10)" = P$blue_dark, "Non-cov ctrl (n = 6)" = P$amber_dark),
                      guide = "none") +
  scale_y_continuous(limits = c(1.0, 15.0), breaks = c(3, 6, 9, 12, 15)) +
  labs(tag = "c",
       title = expression(paste(bold("Mech-3: Non-covalent baseline inversion ("), bolditalic("n"), bold(" = 16)"))),
       x = NULL, y = "Non-covalent score") +
  theme_s5(grid_y = TRUE, tag_x = 0.015) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(7, "pt"),
    legend.spacing.x = unit(4, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1))

# ==============================================================================
# Panel d: Mech-4 CYP Fe-coordination distance window and plant GST gating
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "fig5_m4_metabolic_16.csv"), stringsAsFactors = FALSE)
df_d_cyp <- df_d[df_d$subgroup == "CYP450", ]
df_d_cyp$cat_lbl <- ifelse(df_d_cyp$expected_is_inhibitor == "True", "CYP Inh. (5/5)", "CYP SoM (5/5)")
df_d_cyp$cat_f <- factor(df_d_cyp$cat_lbl, levels = c("CYP Inh. (5/5)", "CYP SoM (5/5)"))
df_d_cyp$short_tag <- gsub("CYP3A4 \\| |CYP51 \\| ", "", df_d_cyp$label)
df_d_cyp$short_tag <- gsub(" \\(MBI\\)", "", df_d_cyp$short_tag)

hl_cyp <- df_d_cyp[df_d_cyp$label %in% c(
  "CYP51 | Prothio-desthio", "CYP3A4 | Prochloraz", "CYP3A4 | Tebuconazole",
  "CYP3A4 | Propiconazole", "CYP3A4 | PBO (MBI)",
  "CYP3A4 | Permethrin", "CYP3A4 | Chlortoluron", "CYP3A4 | Fipronil"
), ]
hl_pos <- list(
  "CYP51 | Prothio-desthio" = c(2.72,  3.68, 0),
  "CYP3A4 | Prochloraz"     = c(3.72,  3.22, 0),
  "CYP3A4 | PBO (MBI)"      = c(3.75,  2.58, 0),
  "CYP3A4 | Tebuconazole"   = c(3.75,  1.85, 0),
  "CYP3A4 | Propiconazole"  = c(2.45,  2.22, 0),
  "CYP3A4 | Permethrin"     = c(3.15, -1.05, 0),
  "CYP3A4 | Chlortoluron"   = c(3.75, -1.42, 0),
  "CYP3A4 | Fipronil"       = c(4.18, -2.18, 0)
)
hl_cyp$tx <- sapply(hl_cyp$label, function(x) hl_pos[[x]][1])
hl_cyp$ty <- sapply(hl_cyp$label, function(x) hl_pos[[x]][2])
hl_cyp$hj <- sapply(hl_cyp$label, function(x) hl_pos[[x]][3])

p_d1 <- ggplot(df_d_cyp, aes(x = min_som_d_A, y = AgroDock, colour = cat_f, shape = cat_f)) +
  annotate("rect", xmin = 2.4, xmax = 5.8, ymin = -3.2, ymax = 0, fill = "#EEF4FA", colour = NA) +
  geom_hline(yintercept = 0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_vline(xintercept = 5.8, colour = P$blue_dark, linetype = "dashed", linewidth = 0.35) +
  geom_point(size = 2.0, stroke = 0) +
  geom_text(
    data = hl_cyp,
    aes(x = tx, y = ty, label = short_tag, hjust = hj),
    vjust = 0.5, family = "Arial", fontface = "plain", size = pt(6.5), show.legend = FALSE
  ) +
  annotate("text", x = 5.65, y = -0.35, hjust = 1, vjust = 1,
           label = "SoM window\n(\u22645.8 \u00C5)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark, lineheight = 0.95) +
  scale_colour_manual(values = c("CYP Inh. (5/5)" = P$amber_dark, "CYP SoM (5/5)" = P$blue_dark),
                      labels = c("Inh. (5/5)", "SoM (5/5)"), name = NULL) +
  scale_shape_manual(values = c("CYP Inh. (5/5)" = 18, "CYP SoM (5/5)" = 16),
                     labels = c("Inh. (5/5)", "SoM (5/5)"), name = NULL) +
  scale_x_continuous(limits = c(2.4, 6.05), breaks = c(3, 4, 5, 6)) +
  scale_y_continuous(limits = c(-3.2, 4.1), breaks = c(-2, 0, 2, 4)) +
  labs(title = NULL, x = "Min SoM-Fe distance (\u00C5)", y = "AgroDock CYP score") +
  theme_s5(grid_x = TRUE, grid_y = TRUE, left_pt = 6.0, right_pt = 6.0) +
  theme(
    plot.margin      = margin(t = 2.0, r = 6.0, b = 5.5, l = 6.0, unit = "pt"),
    legend.position  = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(3.0, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

gst_short_map <- c(
  "ZmGST1 | Atrazine"           = "Zm1 Atz",
  "ZmGST1 | Acetochlor"         = "Zm1 Ace",
  "ZmGST1 | Metolachlor"        = "Zm1 Met",
  "AtGSTF2 | Acetochlor"        = "At2 Ace",
  "ZmGST1 | Glyphosate (ctrl)"  = "Zm1 Gly (ctrl)",
  "AtGSTF2 | Glufosinate (ctrl)" = "At2 Glu (ctrl)"
)
df_d_gst <- df_d[df_d$subgroup == "Plant_GST", ]
df_d_gst$is_ctrl <- df_d_gst$expected_gst_substrate == "False"
df_d_gst$grp_col <- ifelse(df_d_gst$is_ctrl, "Ctrl rej. (2/2)", "Hit (4/4)")
df_d_gst <- df_d_gst[order(df_d_gst$is_ctrl, df_d_gst$gst_conf), ]
df_d_gst$short_lbl <- unname(gst_short_map[df_d_gst$label])
df_d_gst$short_f <- factor(df_d_gst$short_lbl, levels = df_d_gst$short_lbl)

df_d_gst$lbl_x <- ifelse(df_d_gst$is_ctrl, df_d_gst$gst_conf - 0.03, df_d_gst$gst_conf + 0.03)
df_d_gst$lbl_hj <- ifelse(df_d_gst$is_ctrl, 1, 0)
df_d_gst$lbl_col <- ifelse(df_d_gst$is_ctrl, "#FFFFFF", "#1F2937")

p_d2 <- ggplot(df_d_gst, aes(x = gst_conf, y = short_f, fill = grp_col)) +
  geom_vline(xintercept = 0.50, colour = P$blue_dark, linetype = "dashed", linewidth = 0.38) +
  geom_col(width = 0.56, colour = NA) +
  geom_text(aes(x = lbl_x, label = sprintf("%.2f", gst_conf), hjust = lbl_hj, colour = lbl_col),
            family = "Arial", fontface = "plain", size = pt(6.5)) +
  scale_colour_identity() +
  annotate("text", x = 0.53, y = 6.72, hjust = 0, vjust = 0.5,
           label = "Gate 0.50",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  scale_fill_manual(values = c("Hit (4/4)" = P$blue_mid, "Ctrl rej. (2/2)" = P$gray_mid), name = NULL) +
  scale_x_continuous(limits = c(0, 0.98), breaks = c(0, 0.4, 0.8), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.55, 1.10))) +
  coord_cartesian(clip = "off") +
  labs(title = NULL, x = "Unclipped conf.", y = NULL) +
  theme_s5(grid_x = TRUE, left_pt = 6.0, right_pt = 16.0) +
  theme(
    plot.margin     = margin(t = 2.0, r = 16.0, b = 5.5, l = 6.0, unit = "pt"),
    legend.position = "bottom",
    legend.key.width = unit(5.0, "pt"),
    legend.spacing.x = unit(3.0, "pt"),
    legend.margin   = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_legend(nrow = 1))

p_d_hdr <- cowplot::ggdraw() +
  draw_label("d", x = 0.025, y = 0.90, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label(expression(paste(bold("Mech-4: CYP reaction window & plant GST gate ("), bolditalic("n"), bold(" = 16)"))),
             x = 0.088, y = 0.88, hjust = 0, vjust = 1,
             fontfamily = "Arial", size = 8.0, colour = "#111111")

p_d_body <- cowplot::plot_grid(p_d1, p_d2, nrow = 1, rel_widths = c(0.54, 0.46))
p_d <- cowplot::plot_grid(p_d_hdr, p_d_body, ncol = 1, rel_heights = c(0.085, 0.915))

# ==============================================================================
# Panel e: 1:1 3D structural mechanistic views across HPPD, DmAChE, and CYP3A4
# ==============================================================================
meta3d <- jsonlite::fromJSON(file.path(asset_dir, "fig5_3d_meta.json"))
rst_hppd <- load_rgba_raster(meta3d$hppd_chelation$rgba,   meta3d$hppd_chelation$w,   meta3d$hppd_chelation$h)
rst_nac  <- load_rgba_raster(meta3d$dmache_nac$rgba,       meta3d$dmache_nac$w,       meta3d$dmache_nac$h)
rst_cyp  <- load_rgba_raster(meta3d$cyp3a4_metabolic$rgba, meta3d$cyp3a4_metabolic$w, meta3d$cyp3a4_metabolic$h)

COL_TEAL <- "#1E7A78"
COL_GOLD <- "#C88A32"
COL_RED  <- "#B23A3E"

make_3d_scene_grob <- function(rst, anchors_spec) {
  # Render 1:1 viewport with projected atomic callouts
  gl <- grid::gList(
    grid::rasterGrob(rst, x = unit(0.5, "npc"), y = unit(0.5, "npc"),
                     width = unit(1, "npc"), height = unit(1, "npc"), interpolate = TRUE)
  )
  for (sp in anchors_spec) {
    tx <- sp$tu; ty <- sp$tv
    lx <- sp$lu; ly <- sp$lv
    sx <- lx + sp$lx_off; sy <- ly + sp$ly_off
    tg <- grid::textGrob(
      sp$label, x = unit(lx, "npc"), y = unit(ly, "npc"),
      hjust = sp$hj, vjust = sp$vj,
      gp = grid::gpar(fontfamily = "Arial", fontface = "plain", fontsize = 6.5,
                      col = sp$col_txt, lineheight = 0.92)
    )
    w_pad <- grid::grobWidth(tg) + unit(2.6, "pt")
    h_pad <- grid::grobHeight(tg) + unit(1.8, "pt")
    cx <- unit(lx, "npc") + (0.5 - sp$hj) * grid::grobWidth(tg)
    cy <- unit(ly, "npc") + (0.5 - sp$vj) * grid::grobHeight(tg)
    bg <- grid::roundrectGrob(
      x = cx, y = cy, width = w_pad, height = h_pad, r = unit(1.2, "pt"),
      gp = grid::gpar(fill = scales::alpha("#FFFFFF", 0.90), col = NA)
    )
    seg <- grid::segmentsGrob(
      x0 = unit(sx, "npc"), y0 = unit(sy, "npc"),
      x1 = unit(tx, "npc"), y1 = unit(ty, "npc"),
      gp = grid::gpar(col = sp$col_line, lwd = 0.62, lty = sp$lty)
    )
    pt_g <- grid::pointsGrob(
      x = unit(tx, "npc"), y = unit(ty, "npc"), pch = 16, size = unit(1.8, "pt"),
      gp = grid::gpar(col = sp$col_line)
    )
    gl <- grid::gList(gl, seg, pt_g, bg, tg)
  }
  grid::gTree(children = gl)
}

sp_item <- function(tu, tv, lu, lv, lx_off, ly_off, label, hj = 0.5, vj = 0.5,
                    col_txt = "#111111", col_line = "#475569", lty = "solid") {
  list(tu = tu, tv = tv, lu = lu, lv = lv, lx_off = lx_off, ly_off = ly_off,
       label = label, hj = hj, vj = vj, col_txt = col_txt, col_line = col_line, lty = lty)
}

a1 <- meta3d$hppd_chelation$proj$anchors; d1 <- meta3d$hppd_chelation$proj$dists
g_hppd <- make_3d_scene_grob(rst_hppd, list(
  sp_item(a1$Co2$uv[1], a1$Co2$uv[2], -0.02, 0.26, 0.08, 0.00, expression("Co"^{"2+"}), 0, 0.5, COL_RED, COL_RED),
  sp_item(d1$chelate1$uv[1], d1$chelate1$uv[2], 1.03, 0.16, -0.22, 0.00,
          sprintf("O-M %.2f/%.2f \u00C5", d1$chelate1$dist_A, d1$chelate2$dist_A), 1, 0.5, P$blue_dark, P$blue_dark, "dashed"),
  sp_item(a1$His226$uv[1], a1$His226$uv[2], 0.50, 0.02, 0.00, 0.04, "His226", 0.5, 0.5),
  sp_item(a1$His308$uv[1], a1$His308$uv[2], 1.03, 0.44, -0.14, 0.00, "His308", 1, 0.5),
  sp_item(a1$Phe381$uv[1], a1$Phe381$uv[2], 1.03, 0.72, -0.14, 0.00, "Phe381", 1, 0.5),
  sp_item(a1$Phe424$uv[1], a1$Phe424$uv[2], -0.02, 0.72, 0.14, 0.00, "Phe424", 0, 0.5)
))

a2 <- meta3d$dmache_nac$proj$anchors; d2 <- meta3d$dmache_nac$proj$dists
g_nac <- make_3d_scene_grob(rst_nac, list(
  sp_item(a2$Ser238$uv[1], a2$Ser238$uv[2], -0.02, 0.26, 0.16, 0.00, "Ser238 OG", 0, 0.5, COL_RED, COL_RED),
  sp_item(d2$ser_nac$uv[1], d2$ser_nac$uv[2], 1.03, 0.52, -0.18, 0.00,
          sprintf("Ser-C %.2f \u00C5", d2$ser_nac$dist_A), 1, 0.5, COL_RED, COL_RED, "dashed"),
  sp_item(a2$His480$uv[1], a2$His480$uv[2], 0.62, 0.02, 0.00, 0.04, "His480", 0.5, 0.5, P$blue_dark, P$blue_dark)
))

a3 <- meta3d$cyp3a4_metabolic$proj$anchors; d3 <- meta3d$cyp3a4_metabolic$proj$dists
g_cyp <- make_3d_scene_grob(rst_cyp, list(
  sp_item(a3$HemeFe$uv[1], a3$HemeFe$uv[2], 1.02, 0.18, -0.16, 0.00, "Heme Fe", 1, 0.5, COL_RED, COL_RED),
  sp_item(a3$Cys442$uv[1], a3$Cys442$uv[2], 1.02, 0.44, -0.20, 0.00, "Cys442", 1, 0.5),
  sp_item(d3$azole_fe$uv[1], d3$azole_fe$uv[2], -0.02, 0.68, 0.22, 0.00,
          sprintf("Triazole N-Fe %.2f \u00C5", d3$azole_fe$dist_A), 0, 0.5, COL_GOLD, COL_GOLD, "dashed"),
  sp_item(d3$som_fe$uv[1], d3$som_fe$uv[2], -0.02, 0.24, 0.22, 0.00,
          sprintf("SoM C-Fe %.2f \u00C5", d3$som_fe$dist_A), 0, 0.5, COL_TEAL, COL_TEAL, "dashed"),
  sp_item(a3$Ala305$uv[1], a3$Ala305$uv[2], -0.02, 0.46, 0.14, 0.00, "Ala305", 0, 0.5)
))

BX_1 <- 0.175; BX_2 <- 0.495; BX_3 <- 0.815; BY_E <- 0.485
VP_SZ <- unit(41, "mm")

p_e <- cowplot::ggdraw() +
  draw_grob(grid::rectGrob(gp = grid::gpar(fill = "#FFFFFF", col = NA))) +
  draw_grob(grid::gTree(children = grid::gList(g_hppd),
                        vp = grid::viewport(x = unit(BX_1, "npc"), y = unit(BY_E, "npc"),
                                            width = VP_SZ, height = VP_SZ, clip = "off"))) +
  draw_grob(grid::gTree(children = grid::gList(g_nac),
                        vp = grid::viewport(x = unit(BX_2, "npc"), y = unit(BY_E, "npc"),
                                            width = VP_SZ, height = VP_SZ, clip = "off"))) +
  draw_grob(grid::gTree(children = grid::gList(g_cyp),
                        vp = grid::viewport(x = unit(BX_3, "npc"), y = unit(BY_E, "npc"),
                                            width = VP_SZ, height = VP_SZ, clip = "off"))) +
  draw_grob(grid::segmentsGrob(x0 = c(0.335, 0.655), x1 = c(0.335, 0.655),
                               y0 = c(0.14, 0.14), y1 = c(0.89, 0.89),
                               gp = grid::gpar(col = P$gray_line, lwd = 0.65))) +
  draw_label("e", x = 0.015, y = 0.994, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label("3D atomic mechanisms across pillars (1:1 aspect)", x = 0.038, y = 0.992, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 8.0, colour = "#111111") +
  draw_label("HPPD (5YWG): Docked tembotrione chelation", x = BX_1, y = 0.880, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$gray_dark) +
  draw_label(sprintf("DmAChE (6XYU): Methomyl-Ser238 NAC (%.2f \u00C5)", d2$ser_nac$dist_A), x = BX_2, y = 0.880, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$gray_dark) +
  draw_label("CYP3A4 (1TQN): Propiconazole vs Permethrin", x = BX_3, y = 0.880, hjust = 0.5, vjust = 0,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = P$gray_dark) +
  draw_grob(grid::segmentsGrob(x0 = 0.11, x1 = 0.14, y0 = 0.048, y1 = 0.048,
                               gp = grid::gpar(col = COL_TEAL, lwd = 3.2))) +
  draw_label("Active enolate / NAC / SoM pose", x = 0.148, y = 0.048, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.45, x1 = 0.48, y0 = 0.048, y1 = 0.048,
                               gp = grid::gpar(col = COL_GOLD, lwd = 3.2))) +
  draw_label("Neutral ctrl / Triazole inhibitor", x = 0.488, y = 0.048, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  draw_grob(grid::segmentsGrob(x0 = 0.77, x1 = 0.80, y0 = 0.048, y1 = 0.048,
                               gp = grid::gpar(col = COL_RED, lwd = 3.2))) +
  draw_label(expression("Co"^{"2+"}*" / Heme Fe / Nuc."), x = 0.808, y = 0.048, hjust = 0, vjust = 0.5,
             fontfamily = "Arial", fontface = "plain", size = 6.5, colour = "#1F2937") +
  theme(plot.margin = margin(t = PANEL_MARGIN_PT[["t"]], r = 2.0,
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"))

# ==============================================================================
# Assemble rows and export (183 x 220 mm, 600 dpi)
# ==============================================================================
row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(0.50, 0.50), align = "h", axis = "tb")
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(0.45, 0.55))

figs5 <- cowplot::plot_grid(row1, row2, p_e, ncol = 1, rel_heights = c(1.16, 0.90, 0.94))
save_pub(figs5, out_base, w_mm = 183, h_mm = 220, dpi = 600)
message("Saved Fig. S5 -> ", out_base)
