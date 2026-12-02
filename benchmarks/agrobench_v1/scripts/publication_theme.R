# =============================================================================
# publication_theme.R — Shared ggplot2 theme, unified palette, and 600-dpi exporter
# =============================================================================
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(cowplot)
  library(svglite)
  library(ragg)
})

# Unified three-hue publication palette
PAL_UNIFIED <- list(
  blue_dark  = "#2F4B6E",
  blue_mid   = "#4A77A8",
  blue_pale  = "#B6CDE2",
  amber_dark = "#C88A32",
  amber_pale = "#E8CA94",
  red_alert  = "#B23A3E",
  red_wash   = "#F3C4C6",
  gray_dark  = "#3E4756",
  gray_mid   = "#6E7582",
  gray_line  = "#D8DDE3",
  gray_bg    = "#F5F7FA"
)

# Load raw RGBA binary raster exported for 3D structural panels
load_rgba_raster <- function(rgba_path, w, h) {
  p <- rgba_path
  if (!file.exists(p)) {
    assets_env <- Sys.getenv("AGROBENCH_ASSETS_DIR", unset = "")
    if (nzchar(assets_env)) {
      cand <- file.path(assets_env, basename(p))
      if (file.exists(cand)) p <- cand
    }
  }
  if (!file.exists(p)) {
    cand2 <- file.path("figure_assets", basename(p))
    if (file.exists(cand2)) p <- cand2
  }
  if (!file.exists(p)) stop("Missing RGBA asset: ", rgba_path)
  raw_bytes <- readBin(p, what = "raw", n = as.integer(w) * as.integer(h) * 4L)
  mat <- matrix(raw_bytes, nrow = 4L, ncol = as.integer(w) * as.integer(h))
  cols <- sprintf("#%02X%02X%02X%02X",
                  as.integer(mat[1L, ]), as.integer(mat[2L, ]),
                  as.integer(mat[3L, ]), as.integer(mat[4L, ]))
  grDevices::as.raster(matrix(cols, nrow = as.integer(h), ncol = as.integer(w), byrow = TRUE))
}

# Convert typographic points to ggplot2 size units
pt <- function(s = 6.5) s / ggplot2::.pt

# Global outer margins (mm) and default panel margins (pt)
CANVAS_PAD_MM   <- c(top = 4.5, right = 4.5, bottom = 4.5, left = 4.5)
PANEL_MARGIN_PT <- c(t = 5.5, r = 7.5, b = 5.5, l = 6.5)

# Apply uniform white outer padding around a figure or cowplot grid
pad_canvas <- function(plot,
                       top_mm    = CANVAS_PAD_MM[["top"]],
                       right_mm  = CANVAS_PAD_MM[["right"]],
                       bottom_mm = CANVAS_PAD_MM[["bottom"]],
                       left_mm   = CANVAS_PAD_MM[["left"]]) {
  cowplot::ggdraw(plot) +
    theme(
      plot.background = element_rect(fill = "#FFFFFF", colour = NA),
      plot.margin     = margin(t = top_mm, r = right_mm, b = bottom_mm, l = left_mm, unit = "mm")
    )
}

# Publication theme with hierarchical Arial typography
theme_pub <- function(base_size = 8.0) {
  theme_classic(base_size = base_size, base_family = "Arial") +
    theme(
      text              = element_text(family = "Arial", face = "plain", colour = "#111111"),
      axis.line         = element_line(linewidth = 0.45, colour = "#111111"),
      axis.ticks        = element_line(linewidth = 0.40, colour = "#111111"),
      axis.ticks.length = unit(2.0, "pt"),
      axis.text         = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#1F2937"),
      axis.title        = element_text(family = "Arial", face = "plain", size = 8.0, colour = "#111111"),
      axis.title.x      = element_text(family = "Arial", face = "plain", size = 8.0, margin = margin(t = 2.5, unit = "pt")),
      axis.title.y      = element_text(family = "Arial", face = "plain", size = 8.0, margin = margin(r = 2.5, unit = "pt")),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0, colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.5, unit = "pt")),
      plot.subtitle     = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#4D4D4D", hjust = 0,
                                       margin = margin(b = 2.0, unit = "pt")),
      legend.title      = element_blank(),
      legend.text       = element_text(family = "Arial", face = "plain", size = 6.5, colour = "#1F2937"),
      legend.key.size   = unit(6.2, "pt"),
      legend.spacing.x  = unit(3.0, "pt"),
      legend.spacing.y  = unit(1.5, "pt"),
      legend.background = element_blank(),
      legend.margin     = margin(0, 0, 0, 0),
      legend.box.margin = margin(t = 1, b = 0, l = 0, r = 0, unit = "pt"),
      strip.background  = element_blank(),
      strip.text        = element_text(family = "Arial", face = "plain", size = 7.0, colour = "#111111",
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      panel.grid        = element_blank(),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"),
      plot.tag          = element_text(size = 10.0, face = "bold", family = "Arial", colour = "#111111",
                                       hjust = 0, vjust = 1,
                                       margin = margin(b = 1.0, r = 1.8, unit = "mm"))
    )
}

# Export SVG, PDF, 600-dpi LZW TIFF, and 600-dpi PNG
save_pub <- function(plot, base, w_mm, h_mm, dpi = 600, pad_mm = CANVAS_PAD_MM) {
  if (!is.null(pad_mm)) {
    if (length(pad_mm) == 1L) pad_mm <- rep(pad_mm, 4L)
    plot <- pad_canvas(plot, top_mm = pad_mm[1], right_mm = pad_mm[2],
                       bottom_mm = pad_mm[3], left_mm = pad_mm[4])
  }
  dir.create(dirname(base), recursive = TRUE, showWarnings = FALSE)
  w <- w_mm / 25.4
  h <- h_mm / 25.4
  svglite::svglite(paste0(base, ".svg"), width = w, height = h)
  print(plot)
  dev.off()
  grDevices::cairo_pdf(paste0(base, ".pdf"), width = w, height = h, family = "Arial")
  print(plot)
  dev.off()
  ragg::agg_tiff(paste0(base, ".tiff"), width = w, height = h, units = "in",
                 res = dpi, compression = "lzw")
  print(plot)
  dev.off()
  ragg::agg_png(paste0(base, ".png"), width = w, height = h, units = "in", res = dpi)
  print(plot)
  dev.off()
  message("saved: ", base)
}
