# Topic-level and overall degradation boxplots using current 6144-D fused features.
# Run prepare_degradation_plot_data.py first, then this script from the project root.
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "degradation_sensitivity_20261220")
figures <- file.path(out, "Figures")
dir.create(figures, showWarnings = FALSE, recursive = TRUE)
obs <- read.csv(file.path(out, "original_degraded_pairs.csv"), stringsAsFactors = FALSE)
topics <- c("Pouring water", "Fast movement", "Typing", "Stirring", "Crumpling paper", "Turning pages")
conditions <- c("Visual degraded", "Audio degraded", "Visual + audio degraded")
source(file.path(root, "edit_plot_palette.R"), local = TRUE)
colors <- unname(manipulation_colors[c("camera angle", "scene", "add music")])
stopifnot(nrow(obs) == 108L, all(is.finite(obs$delta)), min(obs$delta) >= 0,
          max(abs(obs$delta - (1 - obs$cosine))) < 1e-12,
          max(abs(obs$cosine - (obs$video_cosine + obs$audio_cosine + obs$text_cosine) / 3)) < 1e-6)
counts <- table(obs$topic_order, obs$video_order, obs$degradation_order)
stopifnot(identical(dim(counts), c(6L, 6L, 3L)), all(counts == 1L))

summarize <- function(values) {
  b <- boxplot.stats(values, coef = 1.5)
  data.frame(n = length(values), mean_delta = mean(values), sd = sd(values),
             minimum = min(values), lower_whisker = b$stats[1], q1 = b$stats[2],
             median = b$stats[3], q3 = b$stats[4], upper_whisker = b$stats[5],
             maximum = max(values), outliers = length(b$out), embedding_dimension = 6144L)
}

topic_values <- list()
topic_summary <- list()
for (i in seq_along(topics)) {
  for (j in seq_along(conditions)) {
    z <- obs[obs$topic_order == i & obs$degradation_order == j, ]
    z <- z[order(z$video_order), ]
    stopifnot(nrow(z) == 6L, all(z$video_order == 1:6),
              all(z$topic == topics[i]), all(z$degradation == conditions[j]))
    k <- length(topic_values) + 1L
    topic_values[[k]] <- z$delta
    topic_summary[[k]] <- cbind(data.frame(topic_order = i, topic = topics[i],
                                         degradation_order = j, degradation = conditions[j]), summarize(z$delta))
  }
}
topic_summary <- do.call(rbind, topic_summary)
write.csv(topic_summary, file.path(out, "degradation_topic_summary.csv"), row.names = FALSE)

# Each topic contributes exactly one mean to each overall degradation box.
overall_values <- lapply(seq_along(conditions), function(j) {
  values <- topic_summary$mean_delta[topic_summary$degradation_order == j]
  stopifnot(length(values) == 6L)
  values
})
overall_summary <- do.call(rbind, lapply(seq_along(conditions), function(j) {
  cbind(data.frame(degradation_order = j, degradation = conditions[j]), summarize(overall_values[[j]]))
}))
write.csv(overall_summary, file.path(out, "degradation_overall_summary.csv"), row.names = FALSE)
for (j in seq_along(conditions)) {
  close <- abs(overall_summary$mean_delta[j] - mean(obs$delta[obs$degradation_order == j]))
  stopifnot(close < 1e-12)
}

upper <- ceiling((max(obs$delta) + 0.008) / 0.02) * 0.02
yticks <- seq(0, upper, by = 0.02)

draw_boxes <- function(values, at, condition_ids) {
  bxp(boxplot(values, plot = FALSE, range = 1.5), at = at, add = TRUE,
      axes = FALSE, outline = TRUE, frame.plot = FALSE, boxwex = 0.52,
      boxfill = colors[condition_ids], boxcol = colors[condition_ids], boxlwd = 1.1,
      medcol = "black", medlwd = 1.25, medlty = 1,
      whiskcol = colors[condition_ids], whisklty = 1, whisklwd = 1.15,
      staplecol = colors[condition_ids], staplelwd = 1.15, staplewex = 0.5,
      outcol = colors[condition_ids], outpch = 16, outcex = 0.8)
  for (k in seq_along(values)) {
    points(at[k], mean(values[[k]]), pch = 23, col = "black", bg = "white", cex = 1.05, lwd = 0.95)
  }
}

draw_topic <- function() {
  par(mfrow = c(2, 3), oma = c(3.6, 3.9, 0.7, 0.6),
      mar = c(4.0, 3.2, 2.4, 1.1), family = "Arial",
      mgp = c(2, 0.65, 0), tcl = 0.22, xaxs = "i", yaxs = "i",
      fg = "black", col.axis = "black", cex = 1, lend = "butt")
  for (topic_number in seq_along(topics)) {
    plot(NA, xlim = c(0.45, 3.55), ylim = c(0, upper), axes = FALSE, xlab = "", ylab = "")
    indices <- (topic_number - 1)*3 + 1:3
    draw_boxes(topic_values[indices], 1:3, 1:3)
    axis(1, at = 1:3, labels = c("Visual", "Audio", "Visual + audio"),
         tick = TRUE, cex.axis = 0.94, gap.axis = -1, lwd = 0.9)
    axis(2, at = yticks, labels = sprintf("%.2f", yticks), las = 1, cex.axis = 0.94, lwd = 0.9)
    box(bty = "o", col = "black", lwd = 0.9)
    mtext(sprintf("(%s) %s", letters[topic_number], topics[topic_number]),
          side = 3, line = 0.7, adj = 0, font = 2, cex = 1.10)
  }
  mtext("\u0394 = 1 \u2212 cosine(original, degraded)", side = 2, outer = TRUE, line = 2.05, cex = 1.07)
  mtext("Degradation", side = 1, outer = TRUE, line = 0.25, cex = 1.07)
  mtext("6144-D fused embeddings; n = 6 video pairs per box. Boxes: IQR; center lines: medians; whiskers: 1.5 IQR; diamonds: means.",
        side = 1, outer = TRUE, line = 2.05, cex = 0.76)
}

draw_overall <- function() {
  par(mfrow = c(1, 1), mar = c(4.8, 5.1, 2.9, 1.1), oma = c(2.1, 0, 0, 0),
      family = "Arial", mgp = c(2.8, 0.7, 0), tcl = 0.22,
      fg = "black", col.axis = "black", cex = 1, xaxs = "i", yaxs = "i")
  positions <- 1:3
  plot(NA, xlim = c(0.35, 3.65), ylim = c(0, upper), axes = FALSE, xlab = "", ylab = "")
  draw_boxes(overall_values, positions, 1:3)
  for (j in seq_along(conditions)) {
    text(positions[j], max(overall_values[[j]]) + 0.005,
         sprintf("%.3f", overall_summary$mean_delta[j]), cex = 0.98, col = "black")
  }
  axis(1, at = positions, labels = c("Visual", "Audio", "Visual + audio"),
       tick = FALSE, cex.axis = 1.00, gap.axis = -1, line = 0.35)
  axis(2, at = yticks, labels = sprintf("%.2f", yticks), las = 1, cex.axis = 0.98, lwd = 0.9)
  box(bty = "o", col = "black", lwd = 0.9)
  mtext("Mean \u0394 within topic", side = 2, line = 3.2, cex = 1.08)
  mtext("Degradation", side = 1, line = 2.6, cex = 1.05)
  mtext("Average degradation effects across six topics", side = 3,
        line = 1.15, adj = 0, font = 2, cex = 1.15)
  mtext("Each box summarizes six topic means; diamonds and numeric labels show overall means.",
        side = 1, outer = TRUE, line = 0.05, cex = 0.78)
  mtext("6144-D fused embeddings; each topic mean averages six video pairs; whiskers: 1.5 IQR.",
        side = 1, outer = TRUE, line = 1.10, cex = 0.78)
}

export_figure <- function(name, draw, width, height) {
  png(file.path(figures, paste0(name, ".png")), width = width*300, height = height*300,
      res = 300, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
  draw()
  dev.off()
  cairo_pdf(file.path(figures, paste0(name, ".pdf")), width = width, height = height,
            bg = "white", pointsize = 11, family = "Arial")
  draw()
  dev.off()
  png(file.path(out, paste0(name, "_preview.png")), width = width*120, height = height*120,
      res = 120, type = "cairo", bg = "white", pointsize = 11, family = "Arial")
  draw()
  dev.off()
}

export_figure("degradation_by_topic_boxplot", draw_topic, 14.4, 8.5)
export_figure("degradation_overall_boxplot", draw_overall, 9, 6.5)
writeLines(c(
  "Figure 2: Degradation effects within each topic, using 6144-D fused video/audio/text embeddings.",
  "Six framed panels in a 2-by-3 layout each contain three boxes: visual (blue), audio (green), and dual degradation (orange), using the existing edit-figure palette.",
  "Each box contains the six original-to-degraded video-pair deltas for that topic and condition. There are 18 boxes and 108 observations.",
  "White diamonds indicate arithmetic means. Center lines show medians, boxes show Tukey hinges (IQR), and whiskers extend to observations within 1.5 IQR.",
  "Only observations beyond the whiskers are drawn as separate points. Background grid lines, separators, repeated legends, and per-panel numeric labels are omitted.",
  "Figure 3: Degradation effects across six topic means, using one within-topic mean per topic and degradation condition.",
  "Each of the three boxes contains six topic means. Each topic mean averages its six video-pair deltas; topics receive equal weight.",
  "The overall figure contains 18 topic means, not 108 individual video-pair observations. Diamonds and labels show the mean of six topic means.",
  "Both boxplot figures share the y-axis range, the blue/green/orange mapping, Arial typography, and black frames from the existing edit-figure style.",
  "These are descriptive distributions over the prepared recordings and topics, not independent experimental replicates or confidence intervals.",
  "Exact per-topic statistics and overall statistics are exported as degradation_topic_summary.csv and degradation_overall_summary.csv."
), file.path(out, "boxplot_captions.txt"))
cat("Created topic and overall degradation boxplots; exported PNG, vector PDF, previews, and numerical summaries.\n")
print(overall_summary, row.names = FALSE, digits = 6)
