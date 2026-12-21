# Group original-to-degraded comparisons by recording condition, across six topics.
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "degradation_sensitivity_20261220")
figures <- file.path(out, "Figures")
dir.create(figures, recursive = TRUE, showWarnings = FALSE)
obs <- read.csv(file.path(out, "original_degraded_pairs.csv"), stringsAsFactors = FALSE)
condition_names <- c("Original", "Background music", "Brightness", "Camera angle", "Focal length", "Scene")
video_orders <- c(1L, 6L, 4L, 2L, 5L, 3L)
source_variants <- list(c("reference_video", "baseline"), c("add_bgm", "music"),
                        c("lower_brightness", "light"), c("different_angle", "angle"),
                        c("zoom_in", "focus"), c("different_scene", "background"))
degradations <- c("Visual degraded", "Audio degraded", "Visual + audio degraded")
source(file.path(root, "edit_plot_palette.R"), local = TRUE)
colors <- unname(manipulation_colors[c("camera angle", "scene", "add music")])
stopifnot(nrow(obs) == 108L, all(is.finite(obs$delta)), min(obs$delta) >= 0,
          max(abs(obs$delta - (1 - obs$cosine))) < 1e-12,
          max(abs(obs$cosine - (obs$video_cosine + obs$audio_cosine + obs$text_cosine)/3)) < 1e-6)
counts <- table(obs$topic_order, obs$video_order, obs$degradation_order)
stopifnot(identical(dim(counts), c(6L, 6L, 3L)), all(counts == 1L))

values <- list()
summary_rows <- list()
for (i in seq_along(condition_names)) {
  for (j in seq_along(degradations)) {
    z <- obs[obs$video_order == video_orders[i] & obs$degradation_order == j, ]
    z <- z[order(z$topic_order), ]
    stopifnot(nrow(z) == 6L, all(z$topic_order == 1:6),
              all(z$source_variant %in% source_variants[[i]]), all(z$degradation == degradations[j]))
    k <- length(values) + 1L
    values[[k]] <- z$delta
    b <- boxplot.stats(z$delta, coef = 1.5)
    summary_rows[[k]] <- data.frame(
      video_condition_order = i, video_condition = condition_names[i], video_order = video_orders[i],
      degradation_order = j, degradation = degradations[j], n = nrow(z),
      mean_delta = mean(z$delta), sd = sd(z$delta), minimum = min(z$delta),
      lower_whisker = b$stats[1], q1 = b$stats[2], median = b$stats[3],
      q3 = b$stats[4], upper_whisker = b$stats[5], maximum = max(z$delta),
      outliers = length(b$out), embedding_dimension = 6144L)
  }
}
summary_rows <- do.call(rbind, summary_rows)
write.csv(summary_rows, file.path(out, "degradation_video_condition_summary.csv"), row.names = FALSE)

upper <- ceiling((max(obs$delta) + 0.008)/0.02)*0.02
yticks <- seq(0, upper, by = 0.02)
draw_figure <- function() {
  par(mfrow = c(2, 3), oma = c(3.6, 3.9, 0.7, 0.6),
      mar = c(4.0, 3.2, 2.4, 1.1), family = "Arial", mgp = c(2, 0.65, 0),
      tcl = 0.22, xaxs = "i", yaxs = "i", fg = "black", col.axis = "black", cex = 1, lend = "butt")
  for (i in seq_along(condition_names)) {
    plot(NA, xlim = c(0.45, 3.55), ylim = c(0, upper), axes = FALSE, xlab = "", ylab = "")
    indices <- (i - 1)*3 + 1:3
    bxp(boxplot(values[indices], plot = FALSE, range = 1.5), at = 1:3, add = TRUE,
        axes = FALSE, outline = TRUE, frame.plot = FALSE, boxwex = 0.52,
        boxfill = colors, boxcol = colors, boxlwd = 1.1,
        medcol = "black", medlwd = 1.25, medlty = 1,
        whiskcol = colors, whisklty = 1, whisklwd = 1.15,
        staplecol = colors, staplelwd = 1.15, staplewex = 0.5,
        outcol = colors, outpch = 16, outcex = 0.8)
    points(1:3, vapply(values[indices], mean, numeric(1)),
           pch = 23, col = "black", bg = "white", cex = 1.05, lwd = 0.95)
    axis(1, at = 1:3, labels = c("Visual", "Audio", "Visual + audio"),
         tick = TRUE, cex.axis = 0.94, gap.axis = -1, lwd = 0.9)
    axis(2, at = yticks, labels = sprintf("%.2f", yticks), las = 1, cex.axis = 0.94, lwd = 0.9)
    box(bty = "o", col = "black", lwd = 0.9)
    mtext(sprintf("(%s) %s", letters[i], condition_names[i]),
          side = 3, line = 0.7, adj = 0, font = 2, cex = 1.10)
  }
  mtext("Variation = 1 \u2212 cosine(original, degraded)", side = 2, outer = TRUE, line = 2.05, cex = 1.07)
  mtext("Degradation", side = 1, outer = TRUE, line = 0.25, cex = 1.07)
  mtext("6144-D fused embeddings; n = 6 topics per box. Boxes: IQR; center lines: medians; whiskers: 1.5 IQR; diamonds: means.",
        side = 1, outer = TRUE, line = 2.05, cex = 0.76)
}

stem <- "degradation_by_video_condition_boxplot"
png(file.path(figures, paste0(stem, ".png")), width = 4320, height = 2550,
    res = 300, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
cairo_pdf(file.path(figures, paste0(stem, ".pdf")), width = 14.4, height = 8.5,
          bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
png(file.path(out, paste0(stem, "_preview.png")), width = 1728, height = 1020,
    res = 120, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
draw_figure()
dev.off()
writeLines(c(
  "Degradation effects grouped by recording condition using 6144-D fused video/audio/text embeddings.",
  "Six framed panels, in order: Original, Background music, Brightness, Camera angle, Focal length, Scene.",
  "Original means each topic's baseline recording. It does not pool all 36 original recordings.",
  "Background music groups add_bgm/music; Brightness groups lower_brightness/light; Camera angle groups different_angle/angle.",
  "Focal length is the requested label for the existing zoom recording group (source variants: zoom_in and focus), not a measured focal-length quantity. Scene groups different_scene/background.",
  "Each box contains six original-to-degraded comparisons, one recording from each action topic under that recording condition. No within-topic averaging is applied.",
  "There are 18 boxes and 108 comparisons. The grouping transposes the within-topic view without changing the paired observations.",
  "Visual degradation is blue, audio degradation is green, and dual degradation is orange, matching the other boxplot figures.",
  "White diamonds show means. Center lines show medians. Box limits are Tukey hinges; whiskers extend to observations within 1.5 IQR; outliers are shown separately.",
  "All panels use the same y-axis range, Arial typography, black frames, and no background grid.",
  "Exact numerical summaries are in degradation_video_condition_summary.csv. These are descriptive distributions, not confidence intervals."
), file.path(out, "video_condition_boxplot_caption.txt"))
cat("Created six recording-condition panels: 18 boxes, 108 comparisons, 6144-D fused features.\n")
print(summary_rows[, c("video_condition", "degradation", "n", "mean_delta")], row.names = FALSE, digits = 5)
