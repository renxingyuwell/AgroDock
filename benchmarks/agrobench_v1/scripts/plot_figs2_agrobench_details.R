#!/usr/bin/env Rscript
# Fig. S2: Detailed composition of PB-Unseen-160 and AgroBench v1.0 across all 574 test cases.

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

src_dir  <- Sys.getenv("AGROBENCH_SOURCE_DATA_DIR", unset = DEFAULT_SRC_DIR)
out_base <- file.path(Sys.getenv("AGROBENCH_FIG_OUT_DIR", unset = DEFAULT_FIG_DIR), "FigS2_agrobench_details")
dir.create(dirname(out_base), recursive = TRUE, showWarnings = FALSE)

P <- PAL_UNIFIED
SZ_LABEL <- 6.5

theme_s2 <- function(grid_y = FALSE, grid_x = FALSE) {
  th <- theme_pub(base_size = 8.0) +
    theme(
      plot.tag.position = c(0.015, 0.995),
      plot.title        = element_text(family = "Arial", face = "bold", size = 8.0,
                                       colour = "#111111", hjust = 0,
                                       margin = margin(t = 0, b = 2.0, unit = "pt")),
      strip.text        = element_text(family = "Arial", face = "plain", size = 7.0,
                                       colour = "#111111", margin = margin(t = 0, b = 1.5, unit = "pt")),
      plot.margin       = margin(t = PANEL_MARGIN_PT[["t"]], r = PANEL_MARGIN_PT[["r"]],
                                 b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
    )
  if (grid_y) th <- th + theme(panel.grid.major.y = element_line(colour = "#ECEFF3", linewidth = 0.28))
  if (grid_x) th <- th + theme(panel.grid.major.x = element_line(colour = "#ECEFF3", linewidth = 0.25))
  th
}

# ==============================================================================
# Panel a: PB-Unseen-160 12-stratum count breakdown
# ==============================================================================
df_a <- read.csv(file.path(src_dir, "figs2_pb160_strata.csv"), stringsAsFactors = FALSE)
df_a$row_grp <- factor(paste(df_a$chain_bucket, df_a$cofactor_bucket, sep = "\n"),
                       levels = rev(c("Single-chain\nWith cofactor", "Single-chain\nNo cofactor",
                                      "Multi-chain\nWith cofactor", "Multi-chain\nNo cofactor")))
rot_map <- c("rigid(<=4)" = "Rigid\n(\u22644 RotB)", "med(5-9)" = "Med\n(5\u20139 RotB)", "flex(>=10)" = "Flex\n(\u226510 RotB)")
df_a$rot_lbl <- factor(rot_map[df_a$rot_bucket], levels = unname(rot_map))

p_a <- ggplot(df_a, aes(x = rot_lbl, y = row_grp, fill = count)) +
  geom_tile(colour = "#FFFFFF", linewidth = 0.8) +
  geom_text(aes(label = count, colour = count >= 18),
            family = "Arial", fontface = "plain", size = pt(7.0)) +
  scale_colour_manual(values = c("FALSE" = "#111111", "TRUE" = "#FFFFFF"), guide = "none") +
  scale_fill_gradient(low = "#E6EFF7", high = P$blue_dark, name = "Count") +
  labs(title = expression(paste(bold("PB-Unseen-160 ("), bolditalic("n"), bold(" = 160) 12 strata"))),
       x = "Ligand flexibility", y = NULL) +
  theme_s2() +
  theme(
    axis.line       = element_blank(),
    axis.ticks      = element_blank(),
    legend.position = "bottom",
    legend.title    = element_text(family = "Arial", face = "plain", size = 6.5),
    legend.key.width  = unit(14, "pt"),
    legend.key.height = unit(4.5, "pt")
  )

# ==============================================================================
# Panel b: AgroBench-Pose challenge categories and resolution distribution
# ==============================================================================
df_b1 <- read.csv(file.path(src_dir, "figs2_pose_challenges.csv"), stringsAsFactors = FALSE)
df_b1 <- df_b1[order(df_b1$count), ]
df_b1$challenge_label <- factor(df_b1$challenge_label, levels = df_b1$challenge_label)

p_b1 <- ggplot(df_b1, aes(x = count, y = challenge_label)) +
  geom_col(width = 0.58, fill = P$amber_dark, colour = NA) +
  geom_text(aes(label = sprintf("%d (%.1f%%)", count, pct)),
            hjust = -0.08, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_x_continuous(limits = c(0, 58), breaks = c(0, 15, 30), expand = c(0, 0)) +
  labs(title = "Pose microenvironments",
       x = expression(paste("Complexes (", italic("n"), " = 82)")),
       y = NULL) +
  coord_cartesian(clip = "off") +
  theme_s2(grid_x = TRUE) +
  theme(plot.margin = margin(t = PANEL_MARGIN_PT[["t"]], r = 12.0,
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"))

df_b2 <- read.csv(file.path(src_dir, "figs2_pose_resolutions.csv"), stringsAsFactors = FALSE)
df_b2$res_num <- suppressWarnings(as.numeric(df_b2$resolution_A))
df_b2 <- df_b2[!is.na(df_b2$res_num), ]
df_b2$x_grp <- factor("All crystal structures")

p_b2 <- ggplot(df_b2, aes(x = x_grp, y = res_num)) +
  geom_violin(fill = P$amber_pale, colour = NA, alpha = 0.65, width = 0.72, trim = TRUE) +
  geom_boxplot(width = 0.24, fill = P$amber_dark, colour = "#1F2937",
               outlier.shape = NA, linewidth = 0.35, alpha = 0.85) +
  annotate("text", x = 1.0, y = 4.22, hjust = 0.5, vjust = 0.5,
           label = sprintf("Med. %.2f \u00C5", median(df_b2$res_num)),
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = "#1F2937") +
  annotate("text", x = 1.0, y = 3.92, hjust = 0.5, vjust = 0.5, parse = TRUE,
           label = sprintf('paste("(", italic("n"), " = %d)")', nrow(df_b2)),
           family = "Arial", size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_y_continuous(limits = c(1.2, 4.45), breaks = c(1.5, 2.0, 2.5, 3.0, 3.5)) +
  scale_x_discrete(labels = expression(paste("All (", italic("n"), " = 82)"))) +
  labs(title = "Resolution", x = NULL, y = "Resolution (\u00C5)") +
  theme_s2(grid_y = TRUE) +
  theme(plot.margin = margin(t = PANEL_MARGIN_PT[["t"]], r = 10.5,
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt"))

p_b <- cowplot::plot_grid(p_b1 + labs(tag = "b"), p_b2, nrow = 1, rel_widths = c(1.48, 0.62), align = "h", axis = "tb") +
  theme(plot.margin = margin(t = 0, r = 4.0, b = 0, l = 0, unit = "pt"))

# ==============================================================================
# Panel c: AgroBench-Mut 21 target families across dev, unseen, and hard-negative splits
# ==============================================================================
df_c <- read.csv(file.path(src_dir, "figs2_mut_targets_sites.csv"), stringsAsFactors = FALSE)
tgt_clean <- c(
  "als" = "ALS", "cyp51" = "CYP51", "cytb" = "Cytb", "sdh" = "SDH",
  "ache_dm" = "DmAChE", "nachr" = "nAChR", "accase" = "ACCase", "ryr" = "RyR",
  "comt" = "COMT", "ache_ag" = "AgAChE", "ppo2" = "PPO2", "gaba" = "GABA-Rdl",
  "ppo2_ddg_reg" = "PPO2 (ddG)", "pyr1" = "PYR1", "vgsc" = "VGSC",
  "hppd" = "HPPD", "epsps" = "EPSPS", "ugt71g1" = "UGT71G1",
  "gid1a" = "GID1A", "4cl" = "4CL", "cad5" = "CAD5"
)
df_c$target_lbl <- unname(tgt_clean[df_c$target])
df_c_long <- rbind(
  data.frame(target_lbl = df_c$target_lbl, total = df_c$total, split_lbl = "Dev (8 targets)", cnt = df_c$dev, stringsAsFactors = FALSE),
  data.frame(target_lbl = df_c$target_lbl, total = df_c$total, split_lbl = "Unseen test (13 targets)", cnt = df_c$test_unseen_targets, stringsAsFactors = FALSE),
  data.frame(target_lbl = df_c$target_lbl, total = df_c$total, split_lbl = "Hard negative (seen)", cnt = df_c$test_seen_target_hard_neg, stringsAsFactors = FALSE)
)
df_c_long <- df_c_long[df_c_long$cnt > 0, ]
ord_t <- df_c$target_lbl[order(df_c$total, df_c$target_lbl)]
df_c_long$target_lbl <- factor(df_c_long$target_lbl, levels = ord_t)
df_c_long$split_lbl <- factor(df_c_long$split_lbl,
                              levels = c("Dev (8 targets)", "Unseen test (13 targets)", "Hard negative (seen)"))

pal_c <- c(
  "Dev (8 targets)"          = P$blue_pale,
  "Unseen test (13 targets)" = P$amber_dark,
  "Hard negative (seen)"     = P$blue_dark
)

p_c <- ggplot(df_c_long, aes(x = cnt, y = target_lbl, fill = split_lbl)) +
  geom_col(width = 0.68, colour = NA) +
  geom_text(data = df_c, aes(x = total, y = factor(target_lbl, levels = ord_t), label = total),
            inherit.aes = FALSE, hjust = -0.2, family = "Arial", fontface = "plain",
            size = pt(SZ_LABEL), colour = "#1F2937") +
  annotate("text", x = 14.5, y = 4.2, hjust = 0, vjust = 0.5, lineheight = 1.1,
           label = "Site depth:\nDirect pocket: 169\nSecond shell: 44\nAllosteric distal: 51",
           family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = P$blue_dark) +
  scale_fill_manual(values = pal_c) +
  scale_x_continuous(limits = c(0, 33), breaks = c(0, 10, 20, 30), expand = c(0, 0)) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  labs(title = expression(paste(bold("AgroBench-Mut 21-target split ("), bolditalic("n"), bold(" = 264)"))),
       x = "Mutation entries", y = NULL) +
  theme_s2(grid_x = TRUE) +
  theme(
    axis.text.y     = element_text(family = "Arial", face = "plain", size = 7.0),
    legend.position = "bottom",
    legend.location = "plot",
    plot.margin     = margin(5.5, 7.5, 5.5, 8.5, unit = "pt")
  )

# ==============================================================================
# Panel d: AgroBench-Mech 68 mechanistic cases by subtype
# ==============================================================================
df_d <- read.csv(file.path(src_dir, "figs2_mech_subtypes.csv"), stringsAsFactors = FALSE)
pil_short <- c(
  "Mech-1_Selectivity"          = "Mech-1 Selectivity",
  "Mech-2_Microstate_Stereo"    = "Mech-2 Microstate/Stereo",
  "Mech-3_Covalent_NAC"         = "Mech-3 Covalent NAC",
  "Mech-4_Metabolic_Resistance" = "Mech-4 CYP/GST Detox"
)
sub_map <- c(
  "cross_species_pair"     = "Cross-species pair",
  "stereoisomer_pair"      = "Chiral stereoisomer pair",
  "microstate_protonation" = "pH 7.4 microstate pair",
  "covalent_warhead"       = "Covalent warhead",
  "noncovalent_control"    = "Noncovalent control",
  "cyp_substrate_som"      = "CYP SOM substrate",
  "gst_detox_substrate"    = "Plant GST substrate",
  "gst_non_substrate_ctrl" = "Plant GST non-substrate",
  "cyp_heme_fe_inhibitor"  = "CYP heme-Fe inhibitor",
  "cyp_inhibitor"          = "CYP non-heme inhibitor"
)
df_d$pil_lbl <- factor(pil_short[df_d$pillar], levels = unname(pil_short))
df_d$sub_lbl <- sub_map[df_d$subtype]
df_d <- df_d[order(-as.integer(df_d$pil_lbl), df_d$count), ]
df_d$sub_lbl <- factor(df_d$sub_lbl, levels = df_d$sub_lbl)

pal_pil <- c(
  "Mech-1 Selectivity"       = P$blue_dark,
  "Mech-2 Microstate/Stereo" = P$blue_mid,
  "Mech-3 Covalent NAC"      = P$gray_dark,
  "Mech-4 CYP/GST Detox"     = P$amber_dark
)

p_d <- ggplot(df_d, aes(x = count, y = sub_lbl, fill = pil_lbl)) +
  geom_col(width = 0.62, colour = NA) +
  geom_text(aes(label = count), hjust = -0.22,
            family = "Arial", fontface = "plain", size = pt(SZ_LABEL), colour = "#1F2937") +
  scale_fill_manual(values = pal_pil) +
  scale_x_continuous(limits = c(0, 22), breaks = c(0, 6, 12, 18), expand = c(0, 0)) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  labs(title = expression(paste(bold("AgroBench-Mech four pillars ("), bolditalic("n"), bold(" = 68)"))),
       x = "Mechanism pairs / cases", y = NULL) +
  theme_s2(grid_x = TRUE) +
  theme(
    plot.title      = element_text(family = "Arial", face = "bold", size = 8.0, colour = "#111111", hjust = 0,
                                   margin = margin(t = 0, r = 6.0, b = 2.0, unit = "pt")),
    axis.text.y     = element_text(family = "Arial", face = "plain", size = 7.0),
    legend.position = "bottom",
    legend.location = "plot",
    legend.margin   = margin(t = 0, r = 6.0, b = 0, l = 0, unit = "pt"),
    plot.margin     = margin(t = PANEL_MARGIN_PT[["t"]], r = 11.0,
                             b = PANEL_MARGIN_PT[["b"]], l = PANEL_MARGIN_PT[["l"]], unit = "pt")
  )

# ==============================================================================
# Assemble rows and export (183 x 194 mm, 600 dpi)
# ==============================================================================
p_a <- p_a + labs(tag = "a")
p_c <- p_c + labs(tag = "c")
p_d <- p_d + labs(tag = "d")

row1 <- cowplot::plot_grid(p_a, p_b, nrow = 1, rel_widths = c(0.85, 1.15))
row2 <- cowplot::plot_grid(p_c, p_d, nrow = 1, rel_widths = c(1.05, 0.95), align = "h", axis = "tb")

figs2 <- cowplot::plot_grid(row1, row2, ncol = 1, rel_heights = c(0.92, 1.18))

save_pub(figs2, out_base, w_mm = 183, h_mm = 194, dpi = 600,
         pad_mm = c(CANVAS_PAD_MM[["top"]], 6.2, CANVAS_PAD_MM[["bottom"]], CANVAS_PAD_MM[["left"]]))
message("Saved Fig. S2 -> ", out_base)
