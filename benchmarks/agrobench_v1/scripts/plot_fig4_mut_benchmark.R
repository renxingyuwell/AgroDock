#!/usr/bin/env Rscript
# Fig. 4: Resistance mutation prediction, cross-resistance flips, and fold-change ranking on AgroBench-Mut (n = 264).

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

src_dir    <- Sys.getenv("AGROBENCH_SOURCE_DATA_DIR", unset = DEFAULT_SRC_DIR)
assets_dir <- DEFAULT_ASSETS_DIR
out_base   <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "Fig4_mut_resistance_benchmark")

P <- PAL_UNIFIED

# Base typography size constants
theme_f4 <- function(grid_x = FALSE, grid_y = FALSE, tag_x = 0.015,
                     left_pt = PANEL_MARGIN_PT[["l"]], right_pt = PANEL_MARGIN_PT[["r"]],
                     bot_pt = PANEL_MARGIN_PT[["b"]], title_l_pt = 13.0) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.title.position = "plot",
      plot.tag.position   = c(tag_x, 0.995),
      plot.tag            = element_text(family = "Arial", face = "bold", size = 10.0, colour = "#111111"),
      plot.title          = element_text(family = "Arial", face = "bold", size = 8.0,
                                         colour = "#111111", hjust = 0,
                                         margin = margin(t = 0, l = title_l_pt, b = 2.5, unit = "pt")),
      axis.title.x        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.title.y        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.text.x         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      axis.text.y         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
      strip.text          = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111"),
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

add_rbox <- function(p, xmin, xmax, ymin, ymax, fill = "#FFFFFF", col = "#CBD5E1",
                     lwd = 0.50, r_mm = 1.6, lty = "solid") {
  p + annotation_custom(
    grid::roundrectGrob(
      r = grid::unit(r_mm, "mm"),
      gp = grid::gpar(fill = fill, col = col, lwd = lwd, lty = lty)
    ),
    xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax
  )
}

# Draw visually circular markers on an anisotropic [0,1] canvas
circle_pts <- function(cx, cy, ry, ar, n = 120) {
  th <- seq(0, 2 * pi, length.out = n)
  data.frame(
    x = cx + (ry / ar) * cos(th),
    y = cy + ry * sin(th)
  )
}

arr_sm <- arrow(length = unit(1.10, "mm"), type = "closed", angle = 24)
arr_xs <- arrow(length = unit(0.90, "mm"), type = "closed", angle = 24)

# ==============================================================================
# Panel a: Dual-axis local-sphere mutant-IFD and evolutionary conservation architecture
# ==============================================================================
micro_meta <- jsonlite::fromJSON(file.path(assets_dir, "fig4a_microsphere_3d_meta.json"))
micro_ras  <- load_rgba_raster(micro_meta$rgba, micro_meta$w, micro_meta$h)
AR_A <- 169.06 / 47.80

p_a_core <- ggplot() +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
  labs(x = NULL, y = NULL) +
  theme_f4(bot_pt = 2.0) +
  theme(
    axis.line    = element_blank(),
    axis.ticks   = element_blank(),
    axis.text.x  = element_blank(),
    axis.text.y  = element_blank(),
    axis.title.x = element_blank(),
    axis.title.y = element_blank(),
    plot.margin  = margin(t = 15.5, r = PANEL_MARGIN_PT[["r"]], b = 2.0, l = PANEL_MARGIN_PT[["l"]], unit = "pt")
  )

# Three-stage backdrop containers
p_a_core <- add_rbox(p_a_core, 0.002, 0.280, 0.015, 0.978, fill = "#F6F9FC", col = "#B4C7DC", lwd = 0.58, r_mm = 1.6)
p_a_core <- add_rbox(p_a_core, 0.302, 0.728, 0.015, 0.978, fill = "#F3F7FC", col = "#9CB8D4", lwd = 0.58, r_mm = 1.6)
p_a_core <- add_rbox(p_a_core, 0.750, 0.998, 0.015, 0.978, fill = "#F6F9FC", col = "#B4C7DC", lwd = 0.58, r_mm = 1.6)

# Stage header pills
p_a_core <- add_rbox(p_a_core, 0.014, 0.268, 0.880, 0.962, fill = "#1F4369", col = NA, r_mm = 1.3)
p_a_core <- add_rbox(p_a_core, 0.314, 0.716, 0.880, 0.962, fill = "#16324F", col = NA, r_mm = 1.3)
p_a_core <- add_rbox(p_a_core, 0.762, 0.986, 0.880, 0.962, fill = "#1F4369", col = NA, r_mm = 1.3)

p_a_core <- p_a_core +
  annotate("text", x = 0.141, y = 0.921, hjust = 0.5, vjust = 0.5,
           label = "1. Local-sphere mutant", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("text", x = 0.515, y = 0.921, hjust = 0.5, vjust = 0.5,
           label = "2. Dual-axis gated scoring engine", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("text", x = 0.874, y = 0.921, hjust = 0.5, vjust = 0.5,
           label = "3. Mechanistic risk readout", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF")

# Left stage: 3D pocket-sphere structural viewport with concentric shells
xmin_m <- 0.014
xmax_m <- 0.268
dx_m   <- xmax_m - xmin_m
ymin_m <- 0.036
ymax_m <- 0.862
dy_m   <- ymax_m - ymin_m

mx    <- xmin_m + micro_meta$mut_uv[1] * dx_m
my    <- ymin_m + micro_meta$mut_uv[2] * dy_m
r5_y  <- (5.0  / micro_meta$field_height) * dy_m
r16_y <- (16.0 / micro_meta$field_height) * dy_m
c5    <- circle_pts(mx, my, r5_y, AR_A)
c16   <- circle_pts(mx, my, r16_y, AR_A)

# Concentric 5 A and 16 A physical scale overlays
p_a_core <- add_rbox(p_a_core, xmin_m - 0.003, xmax_m + 0.003, ymin_m - 0.005, ymax_m + 0.005,
                     fill = "#FFFFFF", col = "#B4C7DC", lwd = 0.55, r_mm = 1.2)
p_a_core <- p_a_core +
  annotation_custom(
    grid::rasterGrob(micro_ras, interpolate = TRUE),
    xmin = xmin_m, xmax = xmax_m, ymin = ymin_m, ymax = ymax_m
  ) +
  geom_polygon(data = c5, aes(x = x, y = y),
               fill = alpha("#C43137", 0.16), colour = "#C43137", linewidth = 0.80) +
  geom_path(data = c16, aes(x = x, y = y),
            colour = "#2462A8", linetype = "dashed", linewidth = 0.72) +
  # 5 A local flexible core callout
  annotate("segment", x = mx - (r5_y / AR_A) * 0.78, xend = mx - (r5_y / AR_A) * 1.48,
           y = my + r5_y * 0.72, yend = my + r5_y * 1.45,
           colour = "#B83237", linewidth = 0.45) +
  annotate("label", x = mx - (r5_y / AR_A) * 1.48, y = my + r5_y * 1.48,
           label = "5 \u00C5 relax", hjust = 1, vjust = 0.1,
           fill = alpha("#FFFFFF", 0.90), linewidth = 0, label.padding = unit(0.10, "lines"),
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#A8232A") +
  # 16 A buffer zone callout
  annotate("label", x = mx - (r16_y / AR_A) * 0.82, y = my - r16_y * 0.72,
           label = "16 \u00C5 buffer", hjust = 0.45, vjust = 0.9,
           fill = alpha("#FFFFFF", 0.92), linewidth = 0, label.padding = unit(0.10, "lines"),
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F4369") +
  # >16 A locked distal scaffold callout
  annotate("label", x = 0.141, y = 0.082,
           label = ">16 \u00C5 lock (0 \u00C5 drift; distal = 0)", hjust = 0.5, vjust = 0.5,
           fill = alpha("#F6F9FC", 0.94), linewidth = 0.35, label.padding = unit(0.16, "lines"),
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#2F3742")

# Connectors from structural viewport to dual-axis modules
p_a_core <- p_a_core +
  annotate("segment", x = 0.280, xend = 0.291, y = 0.490, yend = 0.490, colour = "#1F4369", linewidth = 0.68) +
  annotate("segment", x = 0.291, xend = 0.291, y = 0.238, yend = 0.672, colour = "#1F4369", linewidth = 0.60) +
  annotate("segment", x = 0.291, xend = 0.312, y = 0.672, yend = 0.672, colour = "#1F4369", linewidth = 0.65, arrow = arr_sm) +
  annotate("segment", x = 0.291, xend = 0.312, y = 0.238, yend = 0.238, colour = "#C47814", linewidth = 0.65, arrow = arr_sm)

# Center stage: Dual-axis gating pipeline
# Upper track: Axis 1 physics-energetics branch
p_a_core <- add_rbox(p_a_core, 0.312, 0.682, 0.480, 0.862, fill = "#E2EEF9", col = "#6692BC", lwd = 0.65, r_mm = 1.4)
p_a_core <- p_a_core +
  annotate("text", x = 0.322, y = 0.844, hjust = 0, vjust = 1,
           label = "Axis 1: Binding perturbation (100% cov.)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F")

# Module 1A: Mutant-IFD & MM/GBSA
p_a_core <- add_rbox(p_a_core, 0.321, 0.494, 0.498, 0.785, fill = "#FFFFFF", col = "#6692BC", lwd = 0.62, r_mm = 1.2)
p_a_core <- add_rbox(p_a_core, 0.328, 0.398, 0.624, 0.712, fill = "#326498", col = NA, r_mm = 1.0)
p_a_core <- add_rbox(p_a_core, 0.404, 0.487, 0.624, 0.712, fill = "#326498", col = NA, r_mm = 1.0)
p_a_core <- add_rbox(p_a_core, 0.328, 0.487, 0.512, 0.602, fill = "#D2E4F5", col = "#7BA3C9", lwd = 0.48, r_mm = 1.0)
p_a_core <- p_a_core +
  annotate("text", x = 0.407, y = 0.752, hjust = 0.5, vjust = 0.5,
           label = "Local physics core", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F4369") +
  annotate("text", x = 0.363, y = 0.668, hjust = 0.5, vjust = 0.5,
           label = "Vinardo", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("text", x = 0.4455, y = 0.668, hjust = 0.5, vjust = 0.5,
           label = "CNN/GBSA", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("text", x = 0.407, y = 0.557, hjust = 0.5, vjust = 0.5,
           label = "asinh \u00D7 w_dist(d)", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F")

# ipTM gate and Boltz-2 fallback routing
p_a_core <- p_a_core +
  annotate("segment", x = 0.494, xend = 0.513, y = 0.642, yend = 0.642, colour = "#16324F", linewidth = 0.62) +
  annotate("polygon", x = c(0.513, 0.526, 0.539, 0.526), y = c(0.642, 0.686, 0.642, 0.598),
           fill = "#16324F", colour = "#16324F", linewidth = 0.65) +
  annotate("point", x = 0.526, y = 0.642, colour = "#FFFFFF", size = 1.2) +
  annotate("text", x = 0.528, y = 0.752, hjust = 0.5, vjust = 0.5, lineheight = 0.86,
           label = "ipTM\n\u2265 0.70", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F") +
  annotate("segment", x = 0.539, xend = 0.562, y = 0.655, yend = 0.722, colour = "#1F4369", linewidth = 0.60, arrow = arr_xs) +
  annotate("segment", x = 0.539, xend = 0.562, y = 0.628, yend = 0.562, colour = P$gray_mid, linetype = "dashed", linewidth = 0.52, arrow = arr_xs)

p_a_core <- add_rbox(p_a_core, 0.562, 0.674, 0.658, 0.788, fill = "#C5DDF4", col = "#1F4369", lwd = 0.72, r_mm = 1.1)
p_a_core <- add_rbox(p_a_core, 0.562, 0.674, 0.498, 0.628, fill = "#FFFFFF", col = P$gray_mid, lty = "dashed", lwd = 0.55, r_mm = 1.1)
p_a_core <- p_a_core +
  annotate("text", x = 0.618, y = 0.723, hjust = 0.5, vjust = 0.5, lineheight = 0.88,
           label = "+ Boltz-2 aff.\nw_bz \u2264 0.32", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F") +
  annotate("text", x = 0.618, y = 0.563, hjust = 0.5, vjust = 0.5, lineheight = 0.88,
           label = ">700 aa OOM\n100% fallback", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark)

# Lower track: Axis 2 evolutionary and structural prior branch
p_a_core <- add_rbox(p_a_core, 0.312, 0.682, 0.036, 0.440, fill = "#FBEBD0", col = "#CC8B2C", lwd = 0.65, r_mm = 1.4)
p_a_core <- p_a_core +
  annotate("text", x = 0.322, y = 0.415, hjust = 0, vjust = 1,
           label = "Axis 2: Catalytic & evolutionary prior",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#854B07")

# Module 2A: Evolutionary conservation and active-site distance
p_a_core <- add_rbox(p_a_core, 0.321, 0.506, 0.056, 0.354, fill = "#FFFFFF", col = "#CC8B2C", lwd = 0.62, r_mm = 1.2)
mini_bh <- c(0.32, 0.46, 0.96, 0.38, 0.28)
df_mb <- data.frame(
  xmin = 0.331 + (seq_along(mini_bh) - 1) * 0.0080,
  xmax = 0.331 + (seq_along(mini_bh) - 1) * 0.0080 + 0.0056,
  ymin = 0.110,
  ymax = 0.110 + mini_bh * 0.185,
  col  = ifelse(seq_along(mini_bh) == 3, "#C47814", "#BCC9D9")
)
p_a_core <- p_a_core +
  geom_rect(data = df_mb, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = col), colour = NA) +
  scale_fill_identity() +
  annotate("segment", x = 0.329, xend = 0.371, y = 0.110, yend = 0.110, colour = P$gray_line, linewidth = 0.40) +
  annotate("text", x = 0.380, y = 0.256, hjust = 0, vjust = 0.5,
           label = "Catalytic geom.", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#854B07") +
  annotate("text", x = 0.380, y = 0.150, hjust = 0, vjust = 0.5,
           label = "ESM-2 (\u2212\u0394logP > 4)", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark)

# Module 2B: Soft tanh gating for distal/low-bind regime
p_a_core <- add_rbox(p_a_core, 0.522, 0.674, 0.056, 0.354, fill = "#FFF6E3", col = "#C47814", lwd = 0.72, r_mm = 1.2)
p_a_core <- add_rbox(p_a_core, 0.531, 0.665, 0.264, 0.342, fill = "#C47814", col = NA, r_mm = 1.0)
u_th <- seq(-2.5, 2.5, length.out = 60)
df_th_mini <- data.frame(
  x = 0.624 + (u_th + 2.5) / 5.0 * 0.040,
  y = 0.122 + 0.036 * tanh(u_th)
)
p_a_core <- p_a_core +
  annotate("segment", x = 0.506, xend = 0.522, y = 0.205, yend = 0.205, colour = "#C47814", linewidth = 0.62, arrow = arr_xs) +
  annotate("text", x = 0.598, y = 0.303, hjust = 0.5, vjust = 0.5,
           label = "Gate: |Bind| < 1.5", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("text", x = 0.598, y = 0.210, hjust = 0.5, vjust = 0.5,
           label = "distal / low-bind", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#854B07") +
  annotate("text", x = 0.531, y = 0.122, hjust = 0, vjust = 0.5,
           label = "tanh \u2264 0.25", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#995205") +
  annotate("segment", x = 0.624, xend = 0.664, y = c(0.160, 0.084), yend = c(0.160, 0.084),
           colour = "#CC8B2C", linetype = "dashed", linewidth = 0.38) +
  geom_path(data = df_th_mini, aes(x = x, y = y), colour = "#B3680C", linewidth = 0.95)

# Dual-axis score fusion
p_a_core <- add_rbox(p_a_core, 0.688, 0.726, 0.352, 0.578, fill = "#16324F", col = NA, r_mm = 1.2)
p_a_core <- p_a_core +
  annotate("segment", x = 0.682, xend = 0.707, y = 0.672, yend = 0.672, colour = "#1F4369", linewidth = 0.65) +
  annotate("segment", x = 0.707, xend = 0.707, y = 0.672, yend = 0.578, colour = "#1F4369", linewidth = 0.65, arrow = arr_xs) +
  annotate("segment", x = 0.682, xend = 0.707, y = 0.238, yend = 0.238, colour = "#C47814", linewidth = 0.65) +
  annotate("segment", x = 0.707, xend = 0.707, y = 0.238, yend = 0.352, colour = "#C47814", linewidth = 0.65, arrow = arr_xs) +
  annotate("text", x = 0.707, y = 0.465, hjust = 0.5, vjust = 0.5,
           label = "Fuse", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#FFFFFF") +
  annotate("segment", x = 0.726, xend = 0.750, y = 0.465, yend = 0.465,
           colour = "#16324F", linewidth = 0.68, arrow = arr_sm)

# Right stage: Orthogonal dual-axis decision quadrant
x0 <- 0.788; x1 <- 0.986; xm <- 0.884
y0 <- 0.175; y1 <- 0.848; ym <- 0.535

p_a_core <- p_a_core +
  annotate("rect", xmin = x0, xmax = xm, ymin = ym, ymax = y1, fill = "#F5D9A6", colour = NA) +
  annotate("rect", xmin = xm, xmax = x1, ymin = y0, ymax = y1, fill = "#F4BFC3", colour = NA) +
  annotate("rect", xmin = x0, xmax = xm, ymin = y0, ymax = ym, fill = "#CEE3F6", colour = NA) +
  annotate("segment", x = xm, xend = xm, y = y0, yend = y1, colour = "#6E8096", linetype = "dashed", linewidth = 0.55) +
  annotate("segment", x = x0, xend = xm, y = ym, yend = ym, colour = "#B3741A", linetype = "dashed", linewidth = 0.55) +
  annotate("segment", x = x0, xend = x1, y = y0, yend = y0, colour = "#111111", linewidth = 0.58, arrow = arr_xs) +
  annotate("segment", x = x0, xend = x0, y = y0, yend = y1, colour = "#111111", linewidth = 0.58, arrow = arr_xs) +
  annotate("point", x = 0.836, y = 0.790, shape = 18, colour = "#995205", size = 2.5) +
  annotate("text", x = 0.836, y = 0.682, hjust = 0.5, vjust = 0.5, lineheight = 0.92,
           label = "Allosteric\nrescue (0.81)", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#7C4204") +
  annotate("text", x = 0.935, y = 0.700, hjust = 0.5, vjust = 0.5, lineheight = 0.92,
           label = "Direct clash\n(high RF)", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#8F1D24") +
  annotate("text", x = 0.836, y = 0.468, hjust = 0.5, vjust = 0.5, lineheight = 0.92,
           label = "Escape /\nsensitive", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F") +
  annotate("segment", x = 0.822, xend = 0.946, y = 0.312, yend = 0.312,
           colour = "#16324F", linewidth = 0.68, arrow = arr_xs) +
  annotate("text", x = 0.884, y = 0.368, hjust = 0.5, vjust = 0.5,
           label = "G143A flip", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F") +
  annotate("point", x = 0.820, y = 0.312, colour = "#1F4369", size = 2.4) +
  annotate("text", x = 0.820, y = 0.232, hjust = 0.5, vjust = 0.5,
           label = "Metyl.", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#16324F") +
  annotate("point", x = 0.948, y = 0.312, colour = "#A8232A", size = 2.4) +
  annotate("text", x = 0.948, y = 0.232, hjust = 0.5, vjust = 0.5,
           label = "Azox.", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#8F1D24") +
  annotate("text", x = xm, y = 0.130, hjust = 0.5, vjust = 0.5,
           label = "1.5", family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark) +
  annotate("text", x = (x0 + x1) / 2, y = 0.062, hjust = 0.5, vjust = 0.5,
           label = "Binding perturbation", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111") +
  annotate("text", x = 0.768, y = (y0 + y1) / 2, hjust = 0.5, vjust = 0.5, angle = 90,
           label = "Evo. constraint", family = "Arial", fontface = "plain", size = pt(6.5), colour = "#111111")

p_a <- cowplot::ggdraw(p_a_core) +
  draw_label("a", x = 0.019, y = 0.986, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label("Controlled local-sphere dual-axis virtual point-mutation modeling", x = 0.043, y = 0.984, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 8.0, colour = "#111111")

# ==============================================================================
# Panel b: Three-cohort blind ROC-AUC forest plot and coverage audit
# ==============================================================================
df_b <- read.csv(file.path(src_dir, "fig4_panel_b_cohorts.csv"), stringsAsFactors = FALSE)
df_b <- df_b[df_b$cohort != "dev_100", ]

m_short_map <- c(
  "agrodock"          = "AgroDock",
  "boltz2_aff"        = "Boltz-2\u2020",
  "gnina_cnnaffinity" = "CNNaffinity",
  "gnina_vinardo"     = "Vinardo",
  "autodock_vina_so"  = "Vina-SO*",
  "gnina_cnnscore"    = "CNNscore",
  "esm2_650m"         = "ESM-2",
  "autodock_vina_rd"  = "Vina-RD",
  "interformer"       = "InterFormer",
  "openmm_mmgbsa"     = "MM/GBSA"
)
m_order <- c("AgroDock", "Boltz-2\u2020", "CNNaffinity", "Vinardo", "Vina-SO*",
             "CNNscore", "ESM-2", "Vina-RD", "InterFormer", "MM/GBSA")

df_b$m_short <- factor(m_short_map[df_b$method], levels = rev(m_order))
df_b$cohort_lbl <- factor(
  ifelse(df_b$cohort == "test_all_164", "Test All (n = 164)",
  ifelse(df_b$cohort == "test_unseen_targets_116", "Unseen (n = 116)",
         "Hard-Neg (n = 48)")),
  levels = c("Hard-Neg (n = 48)", "Unseen (n = 116)", "Test All (n = 164)")
)

df_b_cov <- df_b[df_b$cohort == "test_all_164", ]
df_b_cov$cov_txt <- ifelse(df_b_cov$coverage_pct < 99.9,
                           sprintf("%.1f%%", df_b_cov$coverage_pct), "100%")
df_b_cov$cov_col <- ifelse(df_b_cov$m_short == "AgroDock", P$blue_dark,
                    ifelse(df_b_cov$coverage_pct < 88, P$red_alert, P$gray_dark))

COHORT_COL <- c(
  "Test All (n = 164)" = P$blue_dark,
  "Unseen (n = 116)"   = P$amber_dark,
  "Hard-Neg (n = 48)"  = P$blue_pale
)
COHORT_SHP <- c("Test All (n = 164)" = 16, "Unseen (n = 116)" = 17, "Hard-Neg (n = 48)" = 15)

COHORT_LABS <- c(
  "Test All (n = 164)" = expression(paste("Test All (", italic("n"), " = 164)")),
  "Unseen (n = 116)"   = expression(paste("Unseen (", italic("n"), " = 116)")),
  "Hard-Neg (n = 48)"  = expression(paste("Hard-Neg (", italic("n"), " = 48)"))
)

p_b <- ggplot(df_b, aes(x = roc_auc, y = m_short, colour = cohort_lbl, shape = cohort_lbl)) +
  geom_vline(xintercept = 0.50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.40) +
  geom_vline(xintercept = 0.96, colour = P$gray_line, linewidth = 0.35) +
  geom_errorbar(
    aes(xmin = roc_ci95_low, xmax = roc_ci95_high, y = m_short),
    orientation = "y", position = position_dodge(width = 0.66),
    width = 0.0, linewidth = 0.45
  ) +
  geom_point(position = position_dodge(width = 0.66), size = 1.65) +
  annotate("text", x = 1.05, y = 10.62, label = "Cov.",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark, hjust = 0.5) +
  geom_text(
    data = df_b_cov,
    aes(x = 1.05, y = m_short, label = cov_txt, colour = cov_col),
    inherit.aes = FALSE, hjust = 0.5, family = "Arial", fontface = "plain", size = pt(6.5)
  ) +
  annotate("text", x = 0.312, y = 10.32, label = "0.692 Test",
           hjust = 0, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 0.312, y = 9.78, label = "0.679 Unseen",
           hjust = 0, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$amber_dark) +
  scale_colour_manual(values = COHORT_COL,
                      breaks = names(COHORT_LABS),
                      labels = COHORT_LABS) +
  scale_shape_manual(values = COHORT_SHP,
                     breaks = names(COHORT_LABS),
                     labels = COHORT_LABS) +
  scale_x_continuous(limits = c(0.30, 1.14), breaks = c(0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                     labels = c("0.4", "0.5", "0.6", "0.7", "0.8", "0.9"), expand = c(0, 0)) +
  coord_cartesian(ylim = c(0.45, 10.85), clip = "off") +
  labs(
    tag = "b",
    title = "Zero-leakage blind mutation ROC-AUC",
    x = "ROC-AUC (95% bootstrap CI)",
    y = NULL, colour = NULL, shape = NULL
  ) +
  theme_f4(grid_x = TRUE, grid_y = TRUE, tag_x = 0.0150, right_pt = 4.0) +
  theme(
    legend.position  = "bottom",
    legend.key.width = unit(7, "pt"),
    legend.spacing.x = unit(3.0, "pt"),
    legend.margin    = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# ==============================================================================
# Panel c: Test-164 family-stratified ROC-AUC heatmap
# ==============================================================================
df_c_raw <- read.csv(file.path(src_dir, "fig4_panel_c_test164_heatmap.csv"), stringsAsFactors = FALSE)

# Compute domain mean and worst-domain summary rows
dom_only <- df_c_raw[df_c_raw$group != "Site depth", ]
agg_list <- lapply(split(dom_only, dom_only$method), function(sub) {
  min_cov <- min(sub$cov_pct)
  rbind(
    data.frame(
      group         = "Robustness",
      stratum_key   = "domain_mean",
      stratum_label = "Domain mean (5)",
      method        = sub$method[1],
      method_label  = sub$method_label[1],
      roc_auc       = mean(sub$roc_auc),
      pr_auc        = NA_real_,
      n_cov         = sum(sub$n_cov),
      n_total       = sum(sub$n_total),
      cov_pct       = min_cov,
      stringsAsFactors = FALSE
    ),
    data.frame(
      group         = "Robustness",
      stratum_key   = "worst_domain",
      stratum_label = "Worst domain",
      method        = sub$method[1],
      method_label  = sub$method_label[1],
      roc_auc       = min(sub$roc_auc),
      pr_auc        = NA_real_,
      n_cov         = min(sub$n_cov),
      n_total       = min(sub$n_total),
      cov_pct       = min_cov,
      stringsAsFactors = FALSE
    )
  )
})
df_c <- rbind(df_c_raw, do.call(rbind, agg_list))

stratum_y_map <- c(
  "Direct pocket (n = 107)"     = 10.75,
  "Second shell (n = 31)"       = 9.75,
  "Allosteric distal (n = 26)"  = 8.75,
  "3A Fungicide (n = 36)"       = 7.25,
  "3B Herbicide (n = 18)"       = 6.25,
  "3C Horm./For. (n = 13)"      = 5.25,
  "3D Cat./Allo. (n = 23)"      = 4.25,
  "3E Insecticide (n = 74)"     = 3.25,
  "Domain mean (5)"             = 1.90,
  "Worst domain"                = 0.90
)
df_c$y_pos <- unname(stratum_y_map[df_c$stratum_label])
df_c$m_col <- factor(df_c$method_label,
                     levels = c("AgroDock", "Boltz-2", "CNNaff", "Vinardo", "Vina-SO*", "ESM-2"))
# Annotate partial-coverage cells with daggers/asterisks
df_c$mark <- ifelse(df_c$cov_pct < 90.0 & df_c$method == "boltz2_aff", "\u2020",
             ifelse(df_c$cov_pct < 90.0 & df_c$method == "autodock_vina_so", "*", ""))
df_c$auc_txt <- paste0(sprintf("%.2f", floor(df_c$roc_auc * 100 + 0.5 + 1e-12) / 100), df_c$mark)
df_c$txt_col <- ifelse(df_c$roc_auc >= 0.72, "#FFFFFF", "#111827")

hi_red  <- df_c[df_c$stratum_key == "allosteric_distal" & df_c$method == "agrodock", ]
hi_blue <- df_c[df_c$stratum_key %in% c("domain_mean", "worst_domain") & df_c$method == "agrodock", ]

stratum_y_labs <- c(
  expression(paste("Direct pocket (", italic("n"), " = 107)")),
  expression(paste("Second shell (", italic("n"), " = 31)")),
  expression(paste("Allosteric distal (", italic("n"), " = 26)")),
  expression(paste("3A Fungicide (", italic("n"), " = 36)")),
  expression(paste("3B Herbicide (", italic("n"), " = 18)")),
  expression(paste("3C Horm./For. (", italic("n"), " = 13)")),
  expression(paste("3D Cat./Allo. (", italic("n"), " = 23)")),
  expression(paste("3E Insecticide (", italic("n"), " = 74)")),
  "Domain mean (5)",
  "Worst domain"
)

p_c <- ggplot(df_c, aes(x = m_col, y = y_pos, fill = roc_auc)) +
  geom_tile(width = 0.96, height = 0.90, colour = "#FFFFFF", linewidth = 0.50) +
  geom_tile(data = hi_red,  width = 0.93, height = 0.87, fill = NA, colour = P$red_alert, linewidth = 0.90) +
  geom_tile(data = hi_blue, width = 0.93, height = 0.87, fill = NA, colour = P$blue_dark, linewidth = 0.90) +
  geom_text(aes(label = auc_txt, colour = txt_col),
            family = "Arial", fontface = "plain", size = pt(6.5)) +
  annotate("text", x = 0.54, y = 8.05, label = "Agro domain (Test-164)",
           hjust = 0, vjust = 0.5, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark) +
  annotate("segment", x = 0.50, xend = 6.50, y = 7.86, yend = 7.86, colour = P$gray_line, linewidth = 0.35) +
  annotate("segment", x = 0.50, xend = 6.50, y = 2.55, yend = 2.55, colour = "#94A3B8", linewidth = 0.52) +
  scale_colour_identity() +
  scale_fill_gradientn(
    colours = c("#F3C4C6", "#F7F8FA", "#B6CDE2", P$blue_dark),
    values  = scales::rescale(c(0.22, 0.50, 0.68, 0.88)),
    limits  = c(0.22, 0.88),
    breaks  = c(0.30, 0.50, 0.70, 0.85),
    name    = "ROC-AUC"
  ) +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_continuous(
    breaks = unname(stratum_y_map),
    labels = stratum_y_labs,
    limits = c(0.35, 11.35),
    expand = c(0, 0)
  ) +
  labs(tag = "c",
       title = expression(paste(bold("Stratified blind accuracy (Test, "), bolditalic("n"), bold(" = 164)"))),
       x = NULL, y = NULL) +
  theme_f4(tag_x = 0.015, left_pt = 4.0, right_pt = 6.0) +
  theme(
    axis.line         = element_blank(),
    axis.ticks        = element_blank(),
    axis.text.x       = element_text(angle = 28, hjust = 1, vjust = 1, size = 7.0),
    axis.text.y       = element_text(size = 7.0),
    legend.position   = "bottom",
    legend.title      = element_text(family = "Arial", face = "plain", size = 6.5, margin = margin(r = 4, unit = "pt")),
    legend.text       = element_text(family = "Arial", face = "plain", size = 6.5),
    legend.key.width  = unit(15, "pt"),
    legend.key.height = unit(4.2, "pt"),
    legend.margin     = margin(t = 1, b = 0, unit = "pt")
  ) +
  guides(fill = guide_colorbar(title.vjust = 0.85))

# ==============================================================================
# Panel d: Cross-resistance reversal summary and showcase pairs
# ==============================================================================
df_d_sum <- read.csv(file.path(src_dir, "fig4_panel_d_flips_summary.csv"), stringsAsFactors = FALSE)
df_d_sum <- df_d_sum[df_d_sum$subset == "ALL_99", ]
df_d_sum$mlbl <- factor(df_d_sum$method_label, levels = rev(c("AgroDock", "Boltz-2\u2020", "Vina-SO*", "Vinardo", "ESM-2")))
df_d_sum$bar_col <- ifelse(df_d_sum$mlbl == "AgroDock", P$blue_dark,
                    ifelse(df_d_sum$mlbl == "Boltz-2\u2020", P$amber_dark,
                    ifelse(df_d_sum$mlbl == "ESM-2", P$red_alert, P$gray_mid)))
df_d_sum$lbl_txt <- ifelse(
  df_d_sum$mlbl == "ESM-2",
  "0.0% (97/99 ties)",
  ifelse(df_d_sum$mlbl == "AgroDock",
         sprintf("%.1f%% (100%%)", df_d_sum$acc_pct),
         sprintf("%.1f%% (%.0f%% cov.)", df_d_sum$acc_pct, df_d_sum$cov_pct))
)

p_d_top <- ggplot(df_d_sum, aes(x = acc_pct, y = mlbl, fill = bar_col)) +
  geom_vline(xintercept = 50, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_col(width = 0.62, colour = NA) +
  geom_text(aes(x = pmax(acc_pct, 1.5) + 2.2, label = lbl_txt),
            hjust = 0, family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = 136.0, y = 5.0, label = "P", hjust = 0,
           family = "Arial", fontface = "italic", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 142.5, y = 5.0, label = " = 2.8e-4", hjust = 0,
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  scale_fill_identity() +
  scale_x_continuous(limits = c(0, 195), breaks = c(0, 50, 100), expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  theme_f4(grid_x = TRUE, bot_pt = 2.0) +
  theme(
    plot.margin = margin(t = 15.5, r = PANEL_MARGIN_PT[["r"]], b = 3.0, l = PANEL_MARGIN_PT[["l"]], unit = "pt")
  )

# Representative cross-resistance flip cases across pesticide classes
df_d_sh_all <- read.csv(file.path(src_dir, "fig4_panel_d_flips_showcase.csv"), stringsAsFactors = FALSE)
keep_orders <- c(1, 2, 4, 6, 7, 8, 9)
df_d_sh <- df_d_sh_all[df_d_sh_all$order %in% keep_orders, ]
short_lig <- function(s) {
  s <- gsub("Metyltetraprole", "Metyl.", s)
  s <- gsub("Pyraclostrobin", "Pyracl.", s)
  s <- gsub("Picoxystrobin", "Picoxy.", s)
  s <- gsub("Fluxapyroxad", "Fluxapy.", s)
  s <- gsub("Isofetamid", "Isofet.", s)
  s <- gsub("Imazethapyr", "Imazeth.", s)
  s <- gsub("Flumetsulam", "Flumet.", s)
  s <- gsub("Bispyribac", "Bispy.", s)
  s
}
df_d_sh$y_short <- sprintf("%s | %s/%s", df_d_sh$mutant_label,
                           short_lig(df_d_sh$pos_ligand_label),
                           short_lig(df_d_sh$neg_ligand_label))
df_d_sh$y_lbl <- factor(df_d_sh$y_short, levels = rev(df_d_sh$y_short))

p_d_bot <- ggplot(df_d_sh, aes(y = y_lbl)) +
  geom_vline(xintercept = 0, colour = P$gray_mid, linetype = "dashed", linewidth = 0.35) +
  geom_segment(aes(x = neg_agro, xend = pos_agro, y = y_lbl, yend = y_lbl),
               colour = "#64748B", linewidth = 0.55) +
  geom_point(aes(x = neg_agro, colour = "Sensitive (counter-res.)"), size = 2.0) +
  geom_point(aes(x = pos_agro, colour = "Resistant"), size = 2.0) +
  geom_text(aes(x = pos_agro + 0.08, label = sprintf("+%.2f", agro_margin)),
            hjust = 0, family = "Arial", fontface = "plain", size = pt(6.5), colour = P$gray_dark) +
  scale_colour_manual(
    values = c("Resistant" = P$red_alert, "Sensitive (counter-res.)" = P$blue_dark),
    breaks = c("Resistant", "Sensitive (counter-res.)"),
    name = NULL
  ) +
  scale_x_continuous(limits = c(-0.75, 2.75), breaks = c(-0.5, 0, 0.5, 1.0, 1.5, 2.0), expand = c(0, 0)) +
  labs(x = "AgroDock disruption score", y = NULL) +
  theme_f4(grid_x = TRUE, grid_y = TRUE) +
  theme(
    plot.margin      = margin(t = 2.0, r = PANEL_MARGIN_PT[["r"]],
                              b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"),
    legend.position  = "bottom",
    legend.spacing.x = unit(4, "pt"),
    legend.margin    = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(colour = guide_legend(nrow = 1))

p_d_stack <- cowplot::plot_grid(p_d_top, p_d_bot, ncol = 1, rel_heights = c(0.36, 0.64), align = "v", axis = "lr")
p_d <- cowplot::ggdraw(p_d_stack) +
  draw_label("d", x = 0.036, y = 0.992, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 10.0, colour = "#111111") +
  draw_label("Same-mutant cross-resistance flips (99 pairs)", x = 0.077, y = 0.990, hjust = 0, vjust = 1,
             fontfamily = "Arial", fontface = "bold", size = 8.0, colour = "#111111")

# ==============================================================================
# Panel e: Quantitative log10(RF) correlation on AgroBench-Mut
# ==============================================================================
df_e_pts <- read.csv(file.path(src_dir, "fig4_panel_e_quant_points.csv"), stringsAsFactors = FALSE)
df_e_pts$sg <- factor(df_e_pts$split_group, levels = c("Test (n = 122)", "Dev (n = 56)"))

hl_meta <- data.frame(
  pair_id = c(
    "b4_06_cytb__pyraclostrobin__G143A",
    "b4_12_cytb__metyltetraprole__G143A",
    "mut_045_RyR_6M2W__chlorantraniliprole__A_G4819E_eqG4946E",
    "mut_075_SDH_2FBW__isofetamid__B_H216Y_eqH272Y"
  ),
  hl_txt = c(
    "Cytb G143A + Pyracl.",
    "Cytb G143A + Metyl.",
    "RyR G4946E + Chlorantran.",
    "SDH H216Y + Isofetamid"
  ),
  lx = c(2.40, 0.45, 2.48, -0.45),
  ly = c(3.25, -0.62, 2.55, 1.85),
  hj = c(0.5, 0.0, 0.5, 0.0),
  vj = c(0.0, 1.0, 0.0, 0.0),
  stringsAsFactors = FALSE
)
df_e_hl <- merge(df_e_pts, hl_meta, by = "pair_id")

SPLIT_LABS <- c(
  "Dev (n = 56)"   = expression(paste("Dev (", italic("n"), " = 56)")),
  "Test (n = 122)" = expression(paste("Test (", italic("n"), " = 122)"))
)

p_e <- ggplot(df_e_pts, aes(x = lit_log10_rf, y = agrodock_score)) +
  geom_hline(yintercept = 0, colour = P$gray_line, linewidth = 0.30, linetype = "dashed") +
  geom_vline(xintercept = 0.5, colour = P$gray_line, linewidth = 0.30, linetype = "dotted") +
  geom_smooth(method = "lm", formula = y ~ x, colour = P$blue_dark, fill = P$blue_pale,
              alpha = 0.35, linewidth = 0.80) +
  geom_point(data = df_e_pts[df_e_pts$sg == "Dev (n = 56)", ],
             aes(shape = sg, fill = sg), colour = P$blue_mid, size = 1.65, stroke = 0.55) +
  geom_point(data = df_e_pts[df_e_pts$sg == "Test (n = 122)", ],
             aes(shape = sg, fill = sg), colour = P$blue_dark, size = 1.75, stroke = 0.25) +
  geom_segment(data = df_e_hl, aes(x = lit_log10_rf, y = agrodock_score, xend = lx, yend = ly),
               colour = "#64748B", linewidth = 0.38) +
  geom_label(data = df_e_hl, aes(x = lx, y = ly, label = hl_txt, hjust = hj, vjust = vj),
             fill = alpha("#FFFFFF", 0.88), linewidth = 0, label.padding = unit(0.12, "lines"),
             family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1E293B") +
  # Statistical annotations with italic symbols
  annotate("text", x = -0.85, y = 5.36, hjust = 0, vjust = 1, label = "All (",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = -0.52, y = 5.36, hjust = 0, vjust = 1, label = "n",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = -0.38, y = 5.36, hjust = 0, vjust = 1, label = " = 178): ",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 0.25, y = 5.36, hjust = 0, vjust = 1, label = "\u03C1",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 0.37, y = 5.36, hjust = 0, vjust = 1, label = " = 0.557 (",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 1.10, y = 5.36, hjust = 0, vjust = 1, label = "P",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = P$blue_dark) +
  annotate("text", x = 1.25, y = 5.36, hjust = 0, vjust = 1, label = " = 7.3e-16)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = P$blue_dark) +

  annotate("text", x = -0.85, y = 4.86, hjust = 0, vjust = 1, label = "Test (",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = -0.41, y = 4.86, hjust = 0, vjust = 1, label = "n",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = -0.27, y = 4.86, hjust = 0, vjust = 1, label = " = 122): ",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = 0.36, y = 4.86, hjust = 0, vjust = 1, label = "\u03C1",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = 0.48, y = 4.86, hjust = 0, vjust = 1, label = " = 0.405 (",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = 1.21, y = 4.86, hjust = 0, vjust = 1, label = "P",
           family = "Arial", fontface = "italic", size = pt(6.5), colour = "#1F2937") +
  annotate("text", x = 1.36, y = 4.86, hjust = 0, vjust = 1, label = " = 3.7e-6)",
           family = "Arial", fontface = "plain", size = pt(6.5), colour = "#1F2937") +
  scale_shape_manual(values = c("Dev (n = 56)" = 21, "Test (n = 122)" = 21),
                     breaks = names(SPLIT_LABS), labels = SPLIT_LABS, name = NULL) +
  scale_fill_manual(values = c("Dev (n = 56)" = "#FFFFFF", "Test (n = 122)" = P$blue_dark),
                    breaks = names(SPLIT_LABS), labels = SPLIT_LABS, name = NULL) +
  scale_x_continuous(limits = c(-0.92, 3.58), breaks = c(0, 1, 2, 3)) +
  scale_y_continuous(limits = c(-1.12, 5.48), breaks = c(0, 1, 2, 3, 4)) +
  labs(
    tag   = "e",
    title = expression(paste(bold("Quantitative fold-resistance correlation ("), bolditalic("n"), bold(" = 178)"))),
    x     = "Experimental log10(RF)",
    y     = "AgroDock disruption score"
  ) +
  theme_f4(grid_x = TRUE, grid_y = TRUE, tag_x = 0.015, right_pt = 8.0) +
  theme(
    legend.position = "bottom",
    legend.margin   = margin(t = 0, b = 0, unit = "pt")
  ) +
  guides(shape = guide_legend(nrow = 1), fill = guide_legend(nrow = 1))

# ==============================================================================
# Assemble rows and export four formats (183 x 206 mm, 600 dpi)
# ==============================================================================
row2 <- cowplot::plot_grid(p_b, p_c, nrow = 1, rel_widths = c(0.54, 0.46), align = "h", axis = "tb")
row3 <- cowplot::plot_grid(p_d, p_e, nrow = 1, rel_widths = c(0.52, 0.48))

fig4 <- cowplot::plot_grid(p_a, row2, row3, ncol = 1, rel_heights = c(0.274, 0.386, 0.340))
save_pub(fig4, out_base, w_mm = 183, h_mm = 206, dpi = 600)
message("Saved Fig. 4 -> ", out_base)
