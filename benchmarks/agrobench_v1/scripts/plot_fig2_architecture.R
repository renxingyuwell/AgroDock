#!/usr/bin/env Rscript
# Fig. 2: AgroDock two-tier architecture, mechanistic validation, and AgroBench v1.0 contract.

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
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig2_architecture_and_agrobench")

P <- PAL_UNIFIED
SZ_LABEL <- 6.5

stats <- jsonlite::fromJSON(file.path(src_dir, "fig2_bench_stats.json"))

theme_fig2 <- function(grid_y = FALSE, grid_x = FALSE) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.012, 0.992),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
    )
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.28))
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# Panel a vector layout helper
add_rbox <- function(p, xmin, xmax, ymin, ymax, fill = "#FFFFFF", col = P$gray_line,
                     lwd = 0.65, r_mm = 1.6, lty = "solid") {
  p + annotation_custom(
    grid::roundrectGrob(
      r = grid::unit(r_mm, "mm"),
      gp = grid::gpar(fill = fill, col = col, lwd = lwd, lty = lty)
    ),
    xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax
  )
}

arr_sm <- arrow(length = unit(1.30, "mm"), type = "closed", angle = 24)

# Panel a: Horizontal two-layer architecture diagram
A_PAL <- list(
  card_border    = "#CBD5E1",
  sub_bg         = "#F8FAFC",
  ink_dark       = "#0F172A",
  ink_mid        = "#475569",
  ink_light      = "#64748B",
  l1_bg          = "#F4F7FA",
  l1_border      = "#C2D3E3",
  l1_dark        = "#23456B",
  l1_mid         = "#456F9D",
  l1_soft        = "#E5EFF8",
  l1_pale        = "#BDD2E6",
  l2_bg          = "#F3F8F5",
  l2_border      = "#BBD5C8",
  l2_dark        = "#2E6B56",
  l2_mid         = "#4A8A72",
  l2_soft        = "#E9F3EE",
  l2_card_border = "#C5DAD0"
)

p_a <- ggplot() +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
  annotate("text", x = 0.028, y = 0.992, hjust = 0, vjust = 1,
           label = "AgroDock two-tier physics-constrained architecture",
           family = "Arial", fontface = "bold", size = pt(8.0), colour = A_PAL$ink_dark)

# Layer 1 and Layer 2 backdrop containers
p_a <- add_rbox(p_a, 0.136, 0.568, 0.025, 0.892, fill = A_PAL$l1_bg, col = A_PAL$l1_border, lwd = 0.70, r_mm = 2.0)
p_a <- add_rbox(p_a, 0.614, 0.866, 0.025, 0.732, fill = A_PAL$l2_bg, col = A_PAL$l2_border, lwd = 0.70, r_mm = 2.0)

# Solid pill headers for Layer 1 and Layer 2
p_a <- add_rbox(p_a, 0.146, 0.450, 0.822, 0.876, fill = A_PAL$l1_dark, col = NA, lwd = 0, r_mm = 1.1)
p_a <- add_rbox(p_a, 0.622, 0.858, 0.664, 0.718, fill = A_PAL$l2_dark, col = NA, lwd = 0, r_mm = 1.1)

p_a <- p_a +
  annotate("text", x = 0.298, y = 0.849, hjust = 0.5, vjust = 0.5,
           label = "Layer 1 \u00B7 Universal physics-constrained core",
           family = "Arial", fontface = "bold", size = pt(6.1), colour = "#FFFFFF") +
  annotate("text", x = 0.740, y = 0.691, hjust = 0.5, vjust = 0.5,
           label = "Layer 2 \u00B7 Agro-specialized adapters",
           family = "Arial", fontface = "bold", size = pt(6.1), colour = "#FFFFFF")

# Col 1: Inputs
p_a <- p_a +
  annotate("text", x = 0.060, y = 0.892, hjust = 0.5, vjust = 1,
           label = "Inputs", family = "Arial", fontface = "bold", size = pt(6.7), colour = A_PAL$ink_dark)

p_a <- add_rbox(p_a, 0.006, 0.114, 0.505, 0.805, fill = "#FFFFFF",    col = A_PAL$card_border, lwd = 0.60, r_mm = 1.4)
p_a <- add_rbox(p_a, 0.006, 0.114, 0.200, 0.472, fill = "#FFFFFF",    col = A_PAL$card_border, lwd = 0.60, r_mm = 1.4)
p_a <- add_rbox(p_a, 0.006, 0.114, 0.032, 0.165, fill = A_PAL$sub_bg, col = A_PAL$card_border, lwd = 0.55, r_mm = 1.2)

p_a <- p_a +
  annotate("text", x = 0.060, y = 0.594, hjust = 0.5, vjust = 0.5,
           label = "Receptor", family = "Arial", fontface = "bold", size = pt(6.2), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.060, y = 0.540, hjust = 0.5, vjust = 0.5,
           label = "Apo / Holo 3D", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_light) +
  annotate("text", x = 0.060, y = 0.284, hjust = 0.5, vjust = 0.5,
           label = "Ligand", family = "Arial", fontface = "bold", size = pt(6.2), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.060, y = 0.232, hjust = 0.5, vjust = 0.5,
           label = "SMILES / SDF", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_light) +
  annotate("text", x = 0.060, y = 0.098, hjust = 0.5, vjust = 0.5, lineheight = 1.08,
           label = "Cofactor \u00B7 Ion\nMut. context",
           family = "Arial", fontface = "plain", size = pt(5.4), colour = A_PAL$ink_mid)

# Col 1 -> Col 2 bus connectors
p_a <- p_a +
  annotate("segment", x = 0.114, xend = 0.124, y = c(0.655, 0.336, 0.098), yend = c(0.655, 0.336, 0.098),
           colour = A_PAL$ink_mid, linewidth = 0.55) +
  annotate("segment", x = 0.124, xend = 0.124, y = 0.098, yend = 0.655,
           colour = A_PAL$ink_mid, linewidth = 0.55) +
  annotate("segment", x = 0.124, xend = 0.141, y = 0.421, yend = 0.421,
           colour = A_PAL$l1_dark, linewidth = 0.65) +
  annotate("segment", x = 0.141, xend = 0.141, y = 0.174, yend = 0.668,
           colour = A_PAL$l1_dark, linewidth = 0.55) +
  annotate("segment", x = 0.141, xend = 0.148, y = c(0.668, 0.421, 0.174), yend = c(0.668, 0.421, 0.174),
           colour = A_PAL$l1_dark, linewidth = 0.55, arrow = arrow(length = unit(0.90, "mm"), type = "closed", angle = 24))

# Col 2: Three complementary docking engines + Local Kabsch alignment branch
p_a <- add_rbox(p_a, 0.148, 0.292, 0.562, 0.774, fill = "#FFFFFF", col = A_PAL$card_border, lwd = 0.60, r_mm = 1.3)
p_a <- add_rbox(p_a, 0.148, 0.292, 0.315, 0.527, fill = "#FFFFFF", col = A_PAL$card_border, lwd = 0.60, r_mm = 1.3)
p_a <- add_rbox(p_a, 0.148, 0.292, 0.068, 0.280, fill = "#FFFFFF", col = A_PAL$card_border, lwd = 0.60, r_mm = 1.3)

p_a <- p_a +
  annotate("text", x = 0.197, y = 0.700, hjust = 0, vjust = 0.5,
           label = "Physics / CNN", family = "Arial", fontface = "bold", size = pt(6.0), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.197, y = 0.632, hjust = 0, vjust = 0.5,
           label = "P2Rank \u00B7 GNINA", family = "Arial", fontface = "plain", size = pt(5.3), colour = A_PAL$ink_light) +
  annotate("text", x = 0.197, y = 0.453, hjust = 0, vjust = 0.5,
           label = "Diffusion", family = "Arial", fontface = "bold", size = pt(6.0), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.197, y = 0.385, hjust = 0, vjust = 0.5,
           label = "DiffDock-L", family = "Arial", fontface = "plain", size = pt(5.3), colour = A_PAL$ink_light) +
  annotate("text", x = 0.197, y = 0.206, hjust = 0, vjust = 0.5,
           label = "Dual Co-folding", family = "Arial", fontface = "bold", size = pt(5.9), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.197, y = 0.138, hjust = 0, vjust = 0.5,
           label = "Boltz-2 \u00B7 Protenix", family = "Arial", fontface = "plain", size = pt(5.1), colour = A_PAL$ink_light)

# Direct crystal frame pass-through for physics/diffusion; Local Kabsch alignment for dual co-folding
p_a <- add_rbox(p_a, 0.303, 0.362, 0.068, 0.365, fill = "#EAF1F8", col = "#8CA8C6", lwd = 0.65, r_mm = 1.4)

p_a <- p_a +
  annotate("segment", x = 0.292, xend = 0.370, y = c(0.668, 0.421), yend = c(0.668, 0.421),
           colour = A_PAL$l1_mid, linewidth = 0.60) +
  annotate("text", x = 0.331, y = 0.545, hjust = 0.5, vjust = 0.5, lineheight = 1.05,
           label = "Crystal\nframe", family = "Arial", fontface = "plain", size = pt(5.0), colour = A_PAL$l1_mid) +
  annotate("segment", x = 0.292, xend = 0.303, y = 0.174, yend = 0.174,
           colour = A_PAL$l1_dark, linewidth = 0.60, arrow = arrow(length = unit(0.90, "mm"), type = "closed", angle = 24)) +
  annotate("text", x = 0.3325, y = 0.186, hjust = 0.5, vjust = 0.5, lineheight = 1.10,
           label = "Local\nKabsch", family = "Arial", fontface = "bold", size = pt(5.7), colour = A_PAL$l1_dark) +
  annotate("text", x = 0.3325, y = 0.100, hjust = 0.5, vjust = 0.5,
           label = "Pocket C\u03B1", family = "Arial", fontface = "plain", size = pt(5.0), colour = A_PAL$ink_mid) +
  annotate("segment", x = 0.362, xend = 0.370, y = 0.174, yend = 0.174,
           colour = A_PAL$l1_mid, linewidth = 0.60) +
  annotate("segment", x = 0.370, xend = 0.370, y = 0.174, yend = 0.668,
           colour = A_PAL$l1_mid, linewidth = 0.60) +
  annotate("segment", x = 0.370, xend = 0.380, y = 0.605, yend = 0.605,
           colour = A_PAL$l1_dark, linewidth = 0.75, arrow = arr_sm)

# Col 3: 3D Consensus Arbitration + Zero-Distortion Gate
p_a <- add_rbox(p_a, 0.380, 0.562, 0.435, 0.774, fill = "#FFFFFF", col = A_PAL$l1_dark, lwd = 0.75, r_mm = 1.5)
p_a <- add_rbox(p_a, 0.380, 0.562, 0.068, 0.354, fill = "#E4EEF7", col = A_PAL$l1_dark, lwd = 0.85, r_mm = 1.5)

# 8-channel signal bar schematic (Ch0 repair, Ch1-6 resonance, Ch7 veto)
ch_x <- seq(0.404, 0.538, length.out = 8)
ch_h <- c(0.072, 0.088, 0.106, 0.095, 0.058, 0.064, 0.118, 0.092)
ch_col <- c(A_PAL$l1_pale, rep(A_PAL$l1_mid, 5), A_PAL$l1_dark, P$red_alert)
ch_df <- data.frame(
  xmin = ch_x - 0.0048, xmax = ch_x + 0.0048,
  ymin = 0.528, ymax = 0.528 + ch_h, fill = ch_col
)

p_a <- p_a +
  annotate("text", x = 0.471, y = 0.746, hjust = 0.5, vjust = 1,
           label = "3D Consensus Arbitration",
           family = "Arial", fontface = "bold", size = pt(6.0), colour = A_PAL$l1_dark) +
  annotate("segment", x = 0.396, xend = 0.546, y = 0.526, yend = 0.526,
           colour = A_PAL$card_border, linewidth = 0.50) +
  annotate("rect", xmin = ch_df$xmin, xmax = ch_df$xmax, ymin = ch_df$ymin, ymax = ch_df$ymax,
           fill = ch_df$fill, colour = NA) +
  annotate("segment", x = 0.396, xend = 0.546, y = 0.616, yend = 0.616,
           linetype = "dashed", colour = P$amber_dark, linewidth = 0.45) +
  annotate("text", x = 0.471, y = 0.464, hjust = 0.5, vjust = 0,
           label = "Ch0 Repair \u00B7 Ch1\u20136 Res. \u00B7 Ch7 Veto",
           family = "Arial", fontface = "plain", size = pt(5.0), colour = A_PAL$ink_mid) +
  annotate("segment", x = 0.471, xend = 0.471, y = 0.435, yend = 0.355,
           colour = A_PAL$l1_dark, linewidth = 0.75, arrow = arr_sm)

# Zero-Distortion Gate details
p_a <- p_a +
  annotate("text", x = 0.420, y = 0.250, hjust = 0, vjust = 0.5,
           label = "Zero-Distortion Gate",
           family = "Arial", fontface = "bold", size = pt(6.0), colour = "#152C47") +
  annotate("text", x = 0.420, y = 0.168, hjust = 0, vjust = 0.5,
           label = "Crystal refine \u00B7 PoseBusters",
           family = "Arial", fontface = "plain", size = pt(5.0), colour = A_PAL$l1_dark)

# Orthogonal routing hub: universal bypass + Layer 2 adapter handoff
p_a <- p_a +
  annotate("segment", x = 0.562, xend = 0.586, y = 0.211, yend = 0.211,
           colour = A_PAL$l1_dark, linewidth = 0.85) +
  annotate("point", x = 0.586, y = 0.211, size = 1.6, colour = A_PAL$l1_dark) +
  annotate("segment", x = 0.586, xend = 0.586, y = 0.211, yend = 0.822,
           colour = A_PAL$l1_dark, linewidth = 0.85) +
  annotate("segment", x = 0.586, xend = 0.882, y = 0.822, yend = 0.822,
           colour = A_PAL$l1_dark, linewidth = 0.85, arrow = arr_sm) +
  annotate("text", x = 0.735, y = 0.852, hjust = 0.5, vjust = 0,
           label = "Universal bypass \u00B7 zero regression",
           family = "Arial", fontface = "bold", size = pt(6.3), colour = A_PAL$l1_dark) +
  annotate("segment", x = 0.586, xend = 0.602, y = 0.211, yend = 0.211,
           colour = A_PAL$l2_mid, linewidth = 0.75) +
  annotate("segment", x = 0.602, xend = 0.602, y = 0.146, yend = 0.558,
           colour = A_PAL$l2_mid, linewidth = 0.75) +
  annotate("segment", x = 0.602, xend = 0.621, y = c(0.558, 0.352, 0.146), yend = c(0.558, 0.352, 0.146),
           colour = A_PAL$l2_mid, linewidth = 0.72, arrow = arrow(length = unit(1.00, "mm"), type = "closed", angle = 24)) +
  annotate("text", x = 0.586, y = 0.095, hjust = 0.5, vjust = 0.5, lineheight = 1.05,
           label = "PB-valid\ncomplex",
           family = "Arial", fontface = "plain", size = pt(5.1), colour = A_PAL$ink_mid)

# Col 4: Layer 2 agro-specialized adapters
p_a <- add_rbox(p_a, 0.622, 0.860, 0.481, 0.635, fill = "#FFFFFF", col = A_PAL$l2_card_border, lwd = 0.65, r_mm = 1.4)
p_a <- add_rbox(p_a, 0.622, 0.860, 0.275, 0.429, fill = "#FFFFFF", col = A_PAL$l2_card_border, lwd = 0.65, r_mm = 1.4)
p_a <- add_rbox(p_a, 0.622, 0.860, 0.069, 0.223, fill = "#FFFFFF", col = A_PAL$l2_card_border, lwd = 0.65, r_mm = 1.4)

p_a <- p_a +
  # Top adapter: 18 A Pocket-Sphere IFD
  annotate("text", x = 0.676, y = 0.582, hjust = 0, vjust = 0.5,
           label = "18 \u00C5 Pocket-Sphere IFD",
           family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.676, y = 0.526, hjust = 0, vjust = 0.5,
           label = "Cofactor wall \u00B7 TIP3P water",
           family = "Arial", fontface = "plain", size = pt(5.3), colour = A_PAL$ink_light) +
  # Dashed coupling arrow: IFD -> Mutant-IFD
  annotate("segment", x = 0.740, xend = 0.740, y = 0.481, yend = 0.431,
           colour = A_PAL$l2_mid, linetype = "dashed", linewidth = 0.55,
           arrow = arrow(length = unit(0.85, "mm"), type = "closed", angle = 24)) +
  annotate("text", x = 0.748, y = 0.456, hjust = 0, vjust = 0.5,
           label = "IFD relax", family = "Arial", fontface = "plain", size = pt(4.9), colour = A_PAL$l2_dark) +
  # Middle adapter: Dual-Axis Virtual Mutation
  annotate("text", x = 0.676, y = 0.376, hjust = 0, vjust = 0.5,
           label = "Dual-Axis Virtual Mutation",
           family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.676, y = 0.320, hjust = 0, vjust = 0.5,
           label = "Mutant-IFD \u0394\u0394G \u00D7 Evo. cons.",
           family = "Arial", fontface = "plain", size = pt(5.2), colour = A_PAL$ink_light) +
  # Bottom adapter: Agro-Mechanism Pillars
  annotate("text", x = 0.676, y = 0.170, hjust = 0, vjust = 0.5,
           label = "Agro-Mechanism Pillars",
           family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$ink_dark) +
  annotate("text", x = 0.676, y = 0.114, hjust = 0, vjust = 0.5,
           label = "Selectivity \u00B7 Stereo/pH \u00B7 NAC \u00B7 CYP/GST",
           family = "Arial", fontface = "plain", size = pt(4.85), colour = A_PAL$ink_light)

# Col 5: Structured Outputs
p_a <- p_a +
  annotate("segment", x = 0.860, xend = 0.882, y = c(0.558, 0.352, 0.146), yend = c(0.558, 0.352, 0.146),
           colour = A_PAL$l2_mid, linewidth = 0.72, arrow = arrow(length = unit(1.00, "mm"), type = "closed", angle = 24)) +
  annotate("text", x = 0.939, y = 0.942, hjust = 0.5, vjust = 1,
           label = "Outputs", family = "Arial", fontface = "bold", size = pt(6.7), colour = A_PAL$ink_dark)

p_a <- add_rbox(p_a, 0.884, 0.994, 0.757, 0.887, fill = A_PAL$l1_soft, col = A_PAL$l1_dark, lwd = 0.75, r_mm = 1.5)
p_a <- add_rbox(p_a, 0.884, 0.994, 0.493, 0.623, fill = A_PAL$l2_soft, col = A_PAL$l2_mid,  lwd = 0.70, r_mm = 1.5)
p_a <- add_rbox(p_a, 0.884, 0.994, 0.287, 0.417, fill = A_PAL$l2_soft, col = A_PAL$l2_mid,  lwd = 0.70, r_mm = 1.5)
p_a <- add_rbox(p_a, 0.884, 0.994, 0.081, 0.211, fill = A_PAL$l2_soft, col = A_PAL$l2_mid,  lwd = 0.70, r_mm = 1.5)

p_a <- p_a +
  annotate("text", x = 0.939, y = 0.842, hjust = 0.5, vjust = 0.5,
           label = "Universal Pose", family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$l1_dark) +
  annotate("text", x = 0.939, y = 0.789, hjust = 0.5, vjust = 0.5,
           label = "PB-valid", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_mid) +
  annotate("text", x = 0.939, y = 0.578, hjust = 0.5, vjust = 0.5,
           label = "Induced-Fit", family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$l2_dark) +
  annotate("text", x = 0.939, y = 0.525, hjust = 0.5, vjust = 0.5,
           label = "Apo\u2013Holo pose", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_mid) +
  annotate("text", x = 0.939, y = 0.372, hjust = 0.5, vjust = 0.5,
           label = "Resistance", family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$l2_dark) +
  annotate("text", x = 0.939, y = 0.319, hjust = 0.5, vjust = 0.5,
           label = "Mutant risk", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_mid) +
  annotate("text", x = 0.939, y = 0.166, hjust = 0.5, vjust = 0.5,
           label = "Mech. Score", family = "Arial", fontface = "bold", size = pt(6.1), colour = A_PAL$l2_dark) +
  annotate("text", x = 0.939, y = 0.113, hjust = 0.5, vjust = 0.5,
           label = "4-pillar audit", family = "Arial", fontface = "plain", size = pt(5.5), colour = A_PAL$ink_mid) +
  theme_void() +
  theme(
    plot.tag          = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
    plot.tag.position = c(0.008, 0.994),
    plot.background   = element_rect(fill = "#FFFFFF", colour = NA),
    plot.margin       = margin(2.5, 2.5, 5.5, 2.5, unit = "pt")
  )

# Panel b: Layer 1 validation — b1 local Kabsch alignment (n=27) + b2 Ch0-Ch7 arbitration channels (n=215)
df_b1 <- read.csv(file.path(src_dir, "fig2_mech_b1_kabsch_align.csv"), stringsAsFactors = FALSE)
df_b1$pair_id <- seq_len(nrow(df_b1))
df_b1_long <- rbind(
  data.frame(pair_id = df_b1$pair_id, mode = "Global C\u03B1", val = pmax(df_b1$global_ca_rmsd, 0.08), stringsAsFactors = FALSE),
  data.frame(pair_id = df_b1$pair_id, mode = "Pocket Kabsch", val = pmax(df_b1$local_ca_rmsd, 0.08), stringsAsFactors = FALSE)
)
df_b1_long$mode <- factor(df_b1_long$mode, levels = c("Global C\u03B1", "Pocket Kabsch"))

p_b1 <- ggplot(df_b1_long, aes(x = mode, y = val)) +
  geom_line(aes(group = pair_id), colour = P$gray_line, linewidth = 0.45) +
  geom_point(aes(colour = mode), size = 1.55, shape = 16, stroke = 0, alpha = 0.88) +
  annotate("text", x = 1.52, y = 112, hjust = 0.5, vjust = 1, lineheight = 1.05,
           label = sprintf("Median\n%.2f\u2192%.2f \u00C5",
                           stats$mech_layer1$global_ca_median,
                           stats$mech_layer1$local_ca_median),
           family = "Arial", fontface = "plain", size = pt(6.2), colour = P$blue_dark) +
  scale_colour_manual(values = c("Global C\u03B1" = P$red_alert, "Pocket Kabsch" = P$blue_dark), guide = "none") +
  scale_y_log10(limits = c(0.08, 128), breaks = c(0.1, 0.5, 2, 10, 35),
                labels = c("0.1", "0.5", "2", "10", "35")) +
  scale_x_discrete(labels = c("Global", "Local")) +
  labs(title = "Local alignment", x = NULL, y = "Receptor C\u03B1 RMSD (\u00C5)") +
  theme_fig2(grid_y = TRUE) +
  theme(plot.margin = margin(5.5, 5.5, 5.5, 10.0, unit = "pt"),
        plot.tag.position = c(0.01, 0.992))

df_b2 <- read.csv(file.path(src_dir, "fig2_mech_b2_channels_215.csv"), stringsAsFactors = FALSE)
df_b2$channel_group <- factor(df_b2$channel_group, levels = df_b2$channel_group)
df_b2$is_base <- factor(ifelse(df_b2$channel_group == "Native Base", "Base", "Channel"),
                        levels = c("Base", "Channel"))

p_b2 <- ggplot(df_b2, aes(x = hit_pct, y = channel_group, fill = is_base)) +
  geom_col(width = 0.60, colour = NA) +
  geom_text(aes(label = sprintf("%.0f%% (%d/%d)", hit_pct, hit_n, total_n)),
            hjust = -0.06, family = "Arial", fontface = "plain",
            size = pt(6.2), colour = "#1F2937") +
  annotate("text", x = 4.0, y = 8.05, hjust = 0, vjust = 1,
           label = sprintf("PB-valid: %.1f%% \u2192 %.1f%%",
                           stats$mech_layer1$pb215_raw_boltz_pb_pct,
                           stats$mech_layer1$pb215_agrodock_pb_pct),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = P$blue_dark) +
  scale_fill_manual(values = c("Base" = P$gray_mid, "Channel" = P$blue_mid), guide = "none") +
  scale_x_continuous(limits = c(0, 140), breaks = c(0, 40, 80), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 1.35))) +
  labs(title = "Arbitration channels (n = 215)", x = "Top-1 hit rate (%)", y = NULL) +
  theme_fig2(grid_x = TRUE) +
  theme(axis.text.y = element_text(family = "Arial", face = "plain", size = 6.5),
        plot.title.position = "plot")

p_b <- cowplot::plot_grid(p_b1 + labs(tag = "b"), p_b2, nrow = 1, rel_widths = c(0.82, 1.18), align = "h", axis = "tb")

# Panel c: Layer 2 validation — c1 Apo-16 IFD + c2 active-site mutation IFD AUC
df_c1 <- read.csv(file.path(src_dir, "fig2_mech_c1_apo16_ifd.csv"), stringsAsFactors = FALSE)
df_c1$pair_id <- seq_len(nrow(df_c1))
df_c1_long <- rbind(
  data.frame(pair_id = df_c1$pair_id, mode = "Rigid", val = df_c1$rigid_rmsd_cap, stringsAsFactors = FALSE),
  data.frame(pair_id = df_c1$pair_id, mode = "18 \u00C5 IFD", val = df_c1$ifd_rmsd_cap, stringsAsFactors = FALSE)
)
df_c1_long$mode <- factor(df_c1_long$mode, levels = c("Rigid", "18 \u00C5 IFD"))

p_c1 <- ggplot(df_c1_long, aes(x = mode, y = val, fill = mode)) +
  geom_hline(yintercept = 2.0, linetype = "dashed", colour = P$gray_mid, linewidth = 0.4) +
  geom_boxplot(width = 0.46, outlier.shape = NA, colour = "#1F2937", linewidth = 0.35, alpha = 0.38) +
  geom_line(aes(group = pair_id), colour = P$gray_line, linewidth = 0.38) +
  geom_point(aes(colour = mode), size = 1.45, shape = 16, stroke = 0, alpha = 0.90) +
  annotate("text", x = 1.52, y = 19.3, hjust = 0.5, vjust = 1, lineheight = 1.05,
           label = sprintf("Hits: %d\u2192%d/16\nMed: %.1f\u2192%.1f \u00C5",
                           stats$mech_layer2$apo16_rigid_hits, stats$mech_layer2$apo16_ifd_hits,
                           stats$mech_layer2$apo16_rigid_med_rmsd, stats$mech_layer2$apo16_ifd_med_rmsd),
           family = "Arial", fontface = "plain", size = pt(6.2), colour = "#8A5B1A") +
  scale_fill_manual(values = c("Rigid" = P$red_alert, "18 \u00C5 IFD" = P$amber_dark), guide = "none") +
  scale_colour_manual(values = c("Rigid" = P$red_alert, "18 \u00C5 IFD" = P$amber_dark), guide = "none") +
  scale_y_continuous(limits = c(0, 19.8), breaks = c(0, 2, 5, 10, 16),
                     labels = c("0", "2", "5", "10", "\u226516"), expand = c(0, 0)) +
  labs(title = "Apo-16 IFD", x = NULL, y = "Ligand RMSD (\u00C5)") +
  theme_fig2(grid_y = TRUE) +
  theme(plot.margin = margin(5.5, 5.5, 5.5, 10.0, unit = "pt"),
        plot.tag.position = c(0.01, 0.992))

df_c2 <- read.csv(file.path(src_dir, "fig2_mech_c2_mut_ifd_auc.csv"), stringsAsFactors = FALSE)
df_c2$method <- factor(df_c2$method, levels = df_c2$method)
pal_c2 <- c(
  "In-place MM/GBSA"   = P$gray_mid,
  "Rigid Vinardo"      = P$blue_pale,
  "Mutant-IFD MM/GBSA" = P$amber_pale,
  "Dual-axis fused"    = P$amber_dark
)

p_c2 <- ggplot(df_c2, aes(x = roc_auc, y = method, fill = method)) +
  geom_vline(xintercept = 0.50, linetype = "dashed", colour = P$gray_mid, linewidth = 0.35) +
  geom_col(width = 0.56, colour = NA) +
  geom_text(aes(label = sprintf("%.3f", roc_auc)),
            hjust = -0.10, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  annotate("text", x = 0.02, y = 4.72, hjust = 0, vjust = 1,
           label = sprintf("Distal: %d/%d zero drift",
                           stats$mech_layer2$bench04_distal_zero_drift_n,
                           stats$mech_layer2$bench04_distal_n),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = P$blue_dark) +
  scale_fill_manual(values = pal_c2, guide = "none") +
  scale_x_continuous(limits = c(0, 1.62), breaks = c(0, 0.5, 1.0), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.45, 1.15))) +
  coord_cartesian(clip = "off") +
  labs(title = "Active-site mut. (n = 38)", x = "ROC-AUC", y = NULL) +
  theme_fig2(grid_x = TRUE) +
  theme(axis.text.y = element_text(family = "Arial", face = "plain", size = 6.5),
        plot.title.position = "plot")

p_c <- cowplot::plot_grid(p_c1 + labs(tag = "c"), p_c2, nrow = 1, rel_widths = c(0.82, 1.18), align = "h", axis = "tb")

# Panel d & e: AgroBench v1.0 dual-layer benchmark overview and MMseqs2 low-homology audit
df_d <- read.csv(file.path(src_dir, "fig2_bench_overview.csv"), stringsAsFactors = FALSE)
df_d$benchmark <- factor(df_d$benchmark,
                         levels = rev(c("PB-Unseen-160", "AgroBench-Pose", "AgroBench-Mut", "AgroBench-Mech")))
df_d$layer_lbl <- factor(ifelse(df_d$layer == "Universal core", "Universal core", "Agro-specialized"),
                         levels = c("Universal core", "Agro-specialized"))
df_d$short_note <- c(
  "PB-Unseen-160"  = "160 (single 76 / multi 84)",
  "AgroBench-Pose" = "82 (70 holo + 12 apo\u2013holo)",
  "AgroBench-Mut"  = "264 (dev 100 · unseen 116 · hard 48)",
  "AgroBench-Mech" = "68 (4 pillars: 18+18+16+16)"
)[as.character(df_d$benchmark)]

p_d <- ggplot(df_d, aes(x = n, y = benchmark, fill = layer_lbl)) +
  geom_col(width = 0.58, colour = NA) +
  geom_text(aes(label = short_note),
            hjust = -0.04, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_fill_manual(values = c("Universal core" = P$blue_dark, "Agro-specialized" = P$amber_dark)) +
  scale_x_continuous(limits = c(0, 740), breaks = c(0, 100, 200, 300), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  guides(fill = guide_legend(nrow = 1)) +
  labs(title = "AgroBench v1.0 dual-layer suite (n = 574)",
       x = "Complexes / mutation pairs", y = NULL) +
  theme_fig2(grid_x = TRUE) +
  theme(
    legend.position = "bottom",
    legend.location = "plot"
  )

df_e <- read.csv(file.path(src_dir, "fig2_seqid_ecdf.csv"), stringsAsFactors = FALSE)
df_e$dataset <- factor(df_e$dataset,
                       levels = c("PB-Unseen-160 (n = 160)", "AgroBench-Pose (n = 82)"))

p_e <- ggplot(df_e, aes(x = seqid_pct, y = cum_pct, colour = dataset)) +
  geom_vline(xintercept = c(30, 40), linetype = "dashed", colour = P$red_alert, linewidth = 0.42) +
  geom_step(linewidth = 0.85, direction = "hv") +
  annotate("text", x = 42.5, y = 24, hjust = 0, vjust = 0, lineheight = 1.14,
           label = sprintf("30%% cutoff: %.1f%% / %.1f%%\n40%% cutoff: %.1f%% / %.1f%%\nPDB vs. Fig. 1 overlap = 0\nMut unseen: %d families (ov=0)",
                           stats$pb_unseen160$seq_lt_30_pct, stats$agrobench_pose$seq_lt_30_pct,
                           stats$pb_unseen160$seq_lt_40_pct, stats$agrobench_pose$seq_lt_40_pct,
                           stats$agrobench_mut$test_unseen_targets_n),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = P$red_alert) +
  scale_colour_manual(values = c("PB-Unseen-160 (n = 160)" = P$blue_dark,
                                 "AgroBench-Pose (n = 82)" = P$amber_dark)) +
  scale_x_continuous(limits = c(0, 100), breaks = c(0, 20, 30, 40, 60, 80, 100), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 104), breaks = c(0, 25, 50, 75, 100), expand = c(0, 0)) +
  guides(colour = guide_legend(nrow = 1)) +
  labs(title = "Low-homology & zero-overlap audit",
       x = "Max sequence identity vs. prior sets (%)", y = "Cumulative share (%)") +
  theme_fig2(grid_y = TRUE) +
  theme(
    legend.position   = "bottom",
    legend.location   = "plot",
    plot.margin       = margin(5.5, 7.5, 5.5, 10.0, unit = "pt"),
    plot.tag.position = c(0.01, 0.992)
  )

# Assemble rows and export four publication formats (183 x 198 mm, 600 dpi)
p_a <- p_a + labs(tag = "a")
p_d <- p_d + labs(tag = "d")
p_e <- p_e + labs(tag = "e")

row2 <- cowplot::plot_grid(p_b, p_c, nrow = 1, rel_widths = c(1.00, 1.00))
row3 <- cowplot::plot_grid(p_d, p_e, nrow = 1, rel_widths = c(1.06, 0.94), align = "h", axis = "tb")

fig2 <- cowplot::plot_grid(p_a, row2, row3, ncol = 1, rel_heights = c(1.04, 0.96, 0.90))
save_pub(fig2, out_base, w_mm = 183, h_mm = 198, dpi = 600)
message("Saved Fig. 2 -> ", out_base)
