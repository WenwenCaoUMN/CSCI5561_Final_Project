# Academic heatmap from the current normalized, matched-condition edit data.
# Run from the project root: Rscript plot_edit_heatmap.R
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "edit_sensitivity_20261218")
obs <- read.csv(file.path(out, "edit_delta_observations.csv"), stringsAsFactors = FALSE)
topic_names <- c("Pouring water", "Fast movement", "Typing", "Stirring", "Crumpling paper", "Turning pages")
edit_names <- c("camera angle", "scene", "lightling", "zoom", "add music")
stopifnot(nrow(obs) == 120L, all(is.finite(obs$delta)),
          "embedding_dimension" %in% names(obs), all(obs$embedding_dimension == 6144L),
          setequal(unique(obs$edit), edit_names))

# Each topic/edit cell averages four conditions. The bottom row averages six topic means.
topic_means <- matrix(NA_real_, nrow = 6, ncol = 5, dimnames = list(topic_names, edit_names))
for (i in seq_along(topic_names)) {
  for (j in seq_along(edit_names)) {
    z <- obs[obs$topic == topic_names[i] & obs$edit == edit_names[j], ]
    stopifnot(nrow(z) == 4L, length(unique(z$condition)) == 4L)
    topic_means[i, j] <- mean(z$delta)
  }
}
values <- rbind(topic_means, "Overall mean" = colMeans(topic_means))
previous <- read.csv(file.path(out, "edit_delta_summary.csv"), stringsAsFactors = FALSE)
for (i in seq_len(nrow(previous))) {
  stopifnot(abs(topic_means[previous$topic[i], previous$edit[i]] - previous$mean[i]) < 1e-12)
}
overall <- read.csv(file.path(out, "edit_type_summary.csv"), stringsAsFactors = FALSE)
stopifnot(max(abs(values[7, ] - overall$matched_mean_delta[match(edit_names, overall$edit)])) < 1e-12)
write.csv(data.frame(topic = rownames(values), values, check.names = FALSE),
          file.path(out, "edit_heatmap_values.csv"), row.names = FALSE)

color_ticks <- pretty(c(0, max(values) * 1.05), n = 5)
color_ticks <- color_ticks[color_ticks >= 0]
color_limit <- max(color_ticks)
stopifnot(min(values) >= 0, max(values) <= color_limit)
palette <- colorRampPalette(c("#F7FBFF", "#DBE9F6", "#9CC4DF", "#4D96C6", "#21679E", "#083B68"))(256)
cell_color <- function(value) palette[pmax(1, pmin(256, floor(value / color_limit * 255) + 1))]

draw_heatmap <- function() {
  layout(matrix(c(1, 2), nrow = 1), widths = c(9.0, 1.25))
  par(mar = c(5.0, 9.0, 3.2, 0.7), oma = c(2.1, 0, 0, 0), family = "Arial",
      mgp = c(2.3, 0.6, 0), tcl = 0, xaxs = "i", yaxs = "i", fg = "black")
  plot(NA, xlim = c(0.5, 5.5), ylim = c(0.5, 7.5), axes = FALSE, xlab = "", ylab = "")
  for (i in seq_len(7)) {
    y <- 8 - i
    for (j in seq_len(5)) {
      fill <- cell_color(values[i, j])
      rect(j - 0.5, y - 0.5, j + 0.5, y + 0.5, col = fill, border = "white", lwd = 0.8)
      rgb <- col2rgb(fill) / 255
      brightness <- sum(c(0.2126, 0.7152, 0.0722) * rgb)
      text(j, y, sprintf("%.3f", values[i, j]),
           col = if (brightness < 0.54) "white" else "#111111",
           cex = 1.05, font = if (i == 7) 2 else 1)
    }
  }
  box(bty = "o", col = "black", lwd = 0.95)
  segments(0.5, 1.5, 5.5, 1.5, col = "black", lwd = 1.15)
  axis(1, at = seq_len(5), labels = edit_names, tick = FALSE, gap.axis = -1,
       cex.axis = 0.97, line = 0.25)
  axis(2, at = 7:2, labels = topic_names, las = 1, tick = FALSE,
       gap.axis = -1, cex.axis = 1.0)
  mtext("Overall mean", side = 2, at = 1, las = 1, line = 0.6, font = 2, cex = 1.0)
  mtext("Manipulation", side = 1, line = 2.5, cex = 1.07)
  mtext("Mean change in fused video embedding similarity", side = 3, line = 1.3,
        adj = 0, font = 2, cex = 1.18)

  par(mar = c(5.0, 0.5, 3.2, 3.7), family = "Arial",
      mgp = c(2.0, 0.6, 0), tcl = -0.25, xaxs = "i", yaxs = "i")
  # The legend occupies the central 75% of the available plot height.
  plot(NA, xlim = c(0, 1), ylim = c(-color_limit/6, color_limit*7/6), axes = FALSE, xlab = "", ylab = "")
  breaks <- seq(0, color_limit, length.out = 257)
  rect(0.10, breaks[-length(breaks)], 0.55, breaks[-1], col = palette, border = NA)
  rect(0.10, 0, 0.55, color_limit, border = "black", lwd = 0.8)
  axis(4, at = color_ticks, labels = sprintf("%.2f", color_ticks),
       pos = 0.55, las = 1, cex.axis = 0.90, lwd = 0, lwd.ticks = 0.7)
  text(0.33, color_limit*1.08, "Mean \u0394", cex = 0.95, xpd = NA)
  mtext("\u0394 = 1 \u2212 cosine(reference, edited); darker cells indicate a larger change.",
        side = 1, outer = TRUE, line = 0.05, cex = 0.78)
  mtext("6144-D fused embeddings; each cell averages four matched conditions; overall mean averages six topics.",
        side = 1, outer = TRUE, line = 1.10, cex = 0.78)
}

png(file.path(out, "edit_sensitivity_heatmap.png"), width = 3180, height = 2160,
    res = 300, type = "cairo", bg = "white", family = "Arial", pointsize = 11)
draw_heatmap()
dev.off()
cairo_pdf(file.path(out, "edit_sensitivity_heatmap.pdf"), width = 10.6, height = 7.2,
          family = "Arial", pointsize = 11, bg = "white")
draw_heatmap()
dev.off()
dir.create(file.path(out, "Figures"), showWarnings = FALSE)
file.copy(file.path(out, "edit_sensitivity_heatmap.pdf"), file.path(out, "Figures", "heatmap.pdf"), overwrite = TRUE)
png(file.path(out, "heatmap_preview.png"), width = 1590, height = 1080,
    res = 150, type = "cairo", bg = "white", family = "Arial", pointsize = 11)
draw_heatmap()
dev.off()
cat("Verified heatmap: 30 topic/edit means, 5 overall means, 120 matched pairs; exported PNG and PDF.\n")
print(round(values, 6))
