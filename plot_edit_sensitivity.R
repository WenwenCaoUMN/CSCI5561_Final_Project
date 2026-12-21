# Six-panel academic figure, using base R only.
# Run from the project root: Rscript plot_edit_sensitivity.R
# Each edit is paired to the original baseline under the same degradation condition.

args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "edit_sensitivity_20261218")
obs <- read.csv(file.path(out, "edit_delta_observations.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(obs) == 120L, all(is.finite(obs$delta)),
          "embedding_dimension" %in% names(obs), all(obs$embedding_dimension == 6144L))

# Calculate both the means and sample SDs in R, from all four conditions.
parts <- split(obs, interaction(obs$topic_order, obs$edit_order, drop = TRUE))
summary <- do.call(rbind, lapply(parts, function(z) {
  stopifnot(nrow(z) == 4L, length(unique(z$condition)) == 4L)
  data.frame(topic_order = z$topic_order[1], topic = z$topic[1],
             edit_order = z$edit_order[1], edit = z$edit[1], n = nrow(z),
             mean = mean(z$delta), sd = sd(z$delta))
}))
summary <- summary[order(summary$topic_order, summary$edit_order), ]
summary$mean_minus_sd <- summary$mean - summary$sd
summary$mean_plus_sd <- summary$mean + summary$sd
crosscheck <- read.csv(file.path(out, "edit_delta_summary.csv"), stringsAsFactors = FALSE)
stopifnot(max(abs(summary$mean - crosscheck$mean)) < 1e-12,
          max(abs(summary$sd - crosscheck$sd)) < 1e-12)
write.csv(summary, file.path(out, "edit_delta_summary.csv"), row.names = FALSE)

# Unified edit effects: six topic blocks and 24 matched-condition pairs per edit.
overall <- do.call(rbind, lapply(unique(summary$edit), function(edit_name) {
  z <- obs[obs$edit == edit_name, ]
  original <- z[z$condition == "Original", ]
  topic_means <- summary$mean[summary$edit == edit_name]
  stopifnot(nrow(z) == 24L, nrow(original) == 6L, length(topic_means) == 6L)
  data.frame(edit = edit_name, topics = length(topic_means), matched_pairs = nrow(z),
             original_pairs = nrow(original), original_mean_delta = mean(original$delta),
             original_sd = sd(original$delta), matched_mean_delta = mean(z$delta),
             sd_of_topic_means = sd(topic_means), matched_condition_sd = sd(z$delta))
}))
overall <- overall[order(-overall$matched_mean_delta), ]
write.csv(overall, file.path(out, "edit_type_summary.csv"), row.names = FALSE)
print(overall, row.names = FALSE, digits = 5)

# Exact manipulation labels requested by the user; retain original keys in observations.
labels <- c("camera angle" = "camera angle", "scene" = "scene", "lightling" = "lightling",
            "zoom" = "zoom", "add music" = "add music")
source(file.path(root, "edit_plot_palette.R"), local = TRUE)
stopifnot(identical(unique(summary$edit), names(labels)))
lower <- min(0, min(summary$mean_minus_sd))
upper <- ceiling(max(summary$mean_plus_sd) / 0.05) * 0.05
ylim <- c(lower, upper)
yticks <- seq(0, upper, by = 0.05)

draw_figure <- function() {
  par(mfrow = c(2, 3), oma = c(3.5, 3.9, 0.7, 0.6),
      mar = c(4.0, 3.2, 2.4, 1.1), family = "Arial",
      mgp = c(2, 0.65, 0), tcl = 0.22, xaxs = "i", yaxs = "i",
      fg = "black", col.axis = "black", cex = 1, lend = "butt")
  for (topic_number in seq_len(6)) {
    z <- summary[summary$topic_order == topic_number, ]
    plot(NA, xlim = c(0.45, 5.55), ylim = ylim, axes = FALSE,
         xlab = "", ylab = "")
    axis(1, at = seq_len(5), labels = unname(labels[z$edit]),
         tick = TRUE, line = 0, cex.axis = 0.94, gap.axis = -1,
         col = "black", lwd = 0.9)
    axis(2, at = yticks, labels = sprintf("%.2f", yticks),
         las = 1, cex.axis = 0.94, col = "black", lwd = 0.9)
    box(bty = "o", col = "black", lwd = 0.9)
    x <- seq_len(5)
    cols <- unname(manipulation_colors[z$edit])
    stopifnot(!anyNA(cols))
    segments(x, z$mean_minus_sd, x, z$mean_plus_sd, col = cols, lwd = 1.4)
    segments(x - 0.09, z$mean_minus_sd, x + 0.09, z$mean_minus_sd, col = cols, lwd = 1.4)
    segments(x - 0.09, z$mean_plus_sd, x + 0.09, z$mean_plus_sd, col = cols, lwd = 1.4)
    points(x, z$mean, pch = 21, bg = cols, col = cols, lwd = 0.6, cex = 1.13)
    mtext(sprintf("(%s) %s", letters[topic_number], z$topic[1]),
          side = 3, line = 0.7, adj = 0, font = 2, cex = 1.10)
  }
  mtext("Variation = 1 \u2212 cosine(original, edited)", side = 2,
        outer = TRUE, line = 2.05, cex = 1.07)
  mtext("Manipulation", side = 1, outer = TRUE, line = 0.25, cex = 1.07)
  mtext("6144-D fused embeddings. Points: mean; bars: \u00b11 SD across four matched conditions (descriptive, related observations).",
        side = 1, outer = TRUE, line = 2.05, cex = 0.76, col = "black")
}

png(file.path(out, "edit_sensitivity_mean_sd.png"), width = 4320, height = 2550,
    res = 300, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
cairo_pdf(file.path(out, "edit_sensitivity_mean_sd.pdf"), width = 14.4, height = 8.5,
          family = "Arial", pointsize = 11, bg = "white")
draw_figure()
dev.off()
dir.create(file.path(out, "Figures"), showWarnings = FALSE)
file.copy(file.path(out, "edit_sensitivity_mean_sd.pdf"), file.path(out, "Figures", "mean_sd.pdf"), overwrite = TRUE)
png(file.path(out, "figure_preview.png"), width = 1728, height = 1020,
    res = 120, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
writeLines(capture.output(sessionInfo()), file.path(out, "R_sessionInfo.txt"))
writeLines(c("Six-panel plot of manipulation effects on equal-weight 6144-D fused video/audio/text embeddings.",
             "Variation = 1 - cosine(original, edited), paired within each condition; original denotes the baseline recording under that condition.",
             "Points show mean and bars show sample SD over original, visual-degraded, audio-degraded and dual-degraded conditions.",
             "Each panel/edit has n=4 matched-condition observations; each edit has 24 pairs across six topics.",
             "Conditions are related observations. Error bars are descriptive SD, not confidence intervals.",
             "Manipulation names: camera angle, scene, lightling, zoom, add music.",
             "The label lightling follows the requested spelling and groups light / lower_brightness.",
             "Style: Arial, black panel frames, consistent blue/green/ochre/purple/vermillion manipulation colors; 300 dpi PNG and embedded-font vector PDF."),
           file.path(out, "figure_caption.txt"))
cat("Created six-panel mean +/- SD figure (PNG and vector PDF).\n")
