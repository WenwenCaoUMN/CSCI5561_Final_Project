# Six panels of original-to-degraded similarity changes, one point per video pair.
# Run prepare_degradation_plot_data.py first, then Rscript plot_degradation_by_video.R.
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "degradation_sensitivity_20261220")
figures <- file.path(out, "Figures")
dir.create(figures, showWarnings = FALSE, recursive = TRUE)
obs <- read.csv(file.path(out, "original_degraded_pairs.csv"), stringsAsFactors = FALSE)
topic_names <- c("Pouring water", "Fast movement", "Typing", "Stirring", "Crumpling paper", "Turning pages")
conditions <- c("Visual degraded", "Audio degraded", "Visual + audio degraded")
xlabels <- c("Reference", "Camera\nangle", "Scene", "Lighting", "Zoom /\nfocus", "Add\nmusic")
colors <- c("#8DB7D8", "#4B87B7", "#123D62")
shapes <- c(16, 17, 15)
line_types <- c(1, 2, 3)
offsets <- c(-0.065, 0, 0.065)

stopifnot(nrow(obs) == 108L, length(unique(obs$original_stem)) == 36L,
          length(unique(obs$degraded_stem)) == 108L,
          all(is.finite(obs$delta)), min(obs$delta) >= 0,
          max(abs(obs$delta - (1 - obs$cosine))) < 1e-12,
          max(abs(obs$cosine - (obs$video_cosine + obs$audio_cosine + obs$text_cosine) / 3)) < 1e-6)
counts <- table(obs$topic_order, obs$video_order, obs$degradation_order)
stopifnot(identical(dim(counts), c(6L, 6L, 3L)), all(counts == 1L))
ticks <- pretty(c(0, max(obs$delta) * 1.08), n = 5)
ticks <- ticks[ticks >= 0]
upper <- max(ticks)

draw_figure <- function() {
  layout(rbind(c(1, 1, 1), 2:4, 5:7), heights = c(0.60, 3.2, 3.2))
  par(oma = c(3.8, 3.7, 0.25, 0.5), mar = c(0, 0, 0, 0),
      family = "Arial", fg = "black", col.axis = "black", lend = "round")
  plot.new()
  text(0, 0.82, "Original-to-degraded video similarity change", adj = c(0, 0.5),
       font = 2, cex = 1.28)
  legend(x = 0.5, y = 0.30, xjust = 0.5, yjust = 0.5,
         legend = conditions, col = colors, pch = shapes, lty = line_types,
         lwd = 1.5, pt.cex = 1.15, horiz = TRUE, bty = "n", cex = 0.99,
         x.intersp = 0.7, seg.len = 2.6)

  for (topic_number in seq_len(6)) {
    par(mar = c(4.15, 3.0, 2.3, 0.85), mgp = c(2.0, 0.65, 0),
        tcl = 0.2, xaxs = "i", yaxs = "i")
    plot(NA, xlim = c(0.6, 6.4), ylim = c(0, upper), axes = FALSE, xlab = "", ylab = "")
    abline(h = ticks[ticks > 0], col = "#E6EBEF", lwd = 0.65)
    axis(1, at = 1:6, labels = xlabels, cex.axis = 0.84, gap.axis = -1, lwd = 0.9)
    axis(2, at = ticks, labels = sprintf("%.2f", ticks), las = 1, cex.axis = 0.92, lwd = 0.9)
    for (condition_number in seq_len(3)) {
      z <- obs[obs$topic_order == topic_number & obs$degradation_order == condition_number, ]
      z <- z[order(z$video_order), ]
      stopifnot(nrow(z) == 6L, all(z$video_order == 1:6))
      lines(z$video_order + offsets[condition_number], z$delta,
            col = colors[condition_number], lty = line_types[condition_number], lwd = 1.5)
    }
    for (condition_number in seq_len(3)) {
      z <- obs[obs$topic_order == topic_number & obs$degradation_order == condition_number, ]
      points(z$video_order + offsets[condition_number], z$delta,
             col = colors[condition_number], pch = shapes[condition_number], cex = 1.10)
    }
    box(bty = "o", col = "black", lwd = 0.9)
    mtext(sprintf("(%s) %s", letters[topic_number], topic_names[topic_number]),
          side = 3, line = 0.7, adj = 0, font = 2, cex = 1.10)
  }
  mtext("\u0394 = 1 \u2212 cosine(original, degraded)", side = 2, outer = TRUE, line = 2.05, cex = 1.06)
  mtext("Video variant", side = 1, outer = TRUE, line = 0.35, cex = 1.05)
  mtext("Each point compares a video with its own degraded version: 108 pairs, using 6144-D video + audio + text embeddings.",
        side = 1, outer = TRUE, line = 1.85, cex = 0.77)
}

png(file.path(figures, "degradation_by_video.png"), width = 4500, height = 2850,
    res = 300, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
cairo_pdf(file.path(figures, "degradation_by_video.pdf"), width = 15, height = 9.5,
          family = "Arial", pointsize = 11, bg = "white")
draw_figure()
dev.off()
png(file.path(out, "figure_preview.png"), width = 1800, height = 1140,
    res = 120, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
writeLines(capture.output(sessionInfo()), file.path(out, "R_sessionInfo.txt"))
writeLines(c(
  "Original-to-degraded video similarity changes using equal-weight 6144-D fused video/audio/text embeddings.",
  "Panels show six action categories. The six x positions are distinct source recordings: reference, angle, scene, lighting, zoom/focus, and added music.",
  "Each point is delta = 1 - cosine(original recording, its own degraded version); larger values indicate larger changes.",
  "Light blue circles/solid lines: visual degradation. Medium blue triangles/dashed lines: audio degradation. Dark blue squares/dotted lines: dual degradation.",
  "There are 36 original recordings and three paired conditions each, giving 108 comparisons. No averaging or error bars are used.",
  "Lines guide the eye across categorical recordings, and small horizontal offsets separate coincident points.",
  "All panels share one y-axis scale. Features, component hashes, source video hashes, and original/degraded pairing were validated before plotting.",
  "The zoom/focus label groups zoom_in recordings with focus recordings, following the existing edit analysis mapping."
), file.path(out, "figure_caption.txt"))
cat("Created the six-panel degradation figure: 108 pairs; PNG, vector PDF, and preview.\n")
