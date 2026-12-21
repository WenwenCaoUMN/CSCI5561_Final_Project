# Overall manipulation effects: mean of six topic means, +/-1 sample SD.
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(script_arg)) dirname(normalizePath(sub("^--file=", "", script_arg[1]))) else getwd()
out <- file.path(root, "outputs", "edit_sensitivity_20261218")
obs <- read.csv(file.path(out, "edit_delta_observations.csv"), stringsAsFactors = FALSE)
edit_names <- c("camera angle", "scene", "lightling", "zoom", "add music")
source(file.path(root, "edit_plot_palette.R"), local = TRUE)
colors <- unname(manipulation_colors[edit_names])
stopifnot(nrow(obs) == 120L, all(is.finite(obs$delta)),
          "embedding_dimension" %in% names(obs), all(obs$embedding_dimension == 6144L))

# Average conditions within topic first; topic, rather than condition, is the unit of SD.
topic_means <- aggregate(delta ~ topic + edit, data = obs, FUN = mean)
result <- do.call(rbind, lapply(edit_names, function(e) {
  z <- topic_means$delta[topic_means$edit == e]
  stopifnot(length(z) == 6L, sum(obs$edit == e) == 24L)
  data.frame(edit = e, topics = length(z), matched_pairs = 24L,
             mean_delta = mean(z), sd_across_topics = sd(z),
             lower = mean(z) - sd(z), upper = mean(z) + sd(z))
}))
overall <- read.csv(file.path(out, "edit_type_summary.csv"), stringsAsFactors = FALSE)
ix <- match(result$edit, overall$edit)
stopifnot(max(abs(result$mean_delta - overall$matched_mean_delta[ix])) < 1e-12,
          max(abs(result$sd_across_topics - overall$sd_of_topic_means[ix])) < 1e-12)
write.csv(result, file.path(out, "edit_bar_summary.csv"), row.names = FALSE)
yticks <- pretty(c(0, max(result$upper) * 1.18), n = 6)
yticks <- yticks[yticks >= 0]
upper <- max(yticks)

draw_bar <- function() {
  par(mar = c(4.8, 5.1, 2.9, 1.1), oma = c(2.1, 0, 0, 0), family = "Arial",
      mgp = c(2.8, 0.7, 0), tcl = 0.22, fg = "black", xaxs = "i", yaxs = "i")
  bar_width <- 0.70
  bar_gap <- 0.70 * 0.48
  positions <- barplot(result$mean_delta, names.arg = rep("", 5),
                       col = colors, border = NA,
                       space = bar_gap / bar_width, width = bar_width, ylim = c(0, upper),
                       xlim = c(0, 5 * (bar_width + bar_gap) + bar_gap),
                       axes = FALSE, xlab = "", ylab = "")
  axis(1, at = positions[, 1], labels = edit_names, tick = FALSE,
       cex.axis = 1.00, gap.axis = -1, line = 0.35)
  axis(2, at = yticks, labels = sprintf("%.2f", yticks),
       las = 1, cex.axis = 0.98, lwd = 0.9)
  segments(par("usr")[1], 0, par("usr")[2], 0, col = "black", lwd = 0.9, xpd = NA)
  x <- positions[, 1]
  segments(x, result$lower, x, result$upper, lwd = 1.25, col = "black")
  segments(x - 0.075, result$lower, x + 0.075, result$lower, lwd = 1.25)
  segments(x - 0.075, result$upper, x + 0.075, result$upper, lwd = 1.25)
  text(x, result$upper + upper * 0.045, sprintf("%.3f", result$mean_delta), cex = 0.98)
  mtext("Manipulation", side = 1, line = 2.6, cex = 1.05)
  mtext("Mean \u0394", side = 2, line = 3.2, cex = 1.08)
  mtext("Average manipulation effects across six topics", side = 3,
        line = 1.15, adj = 0, font = 2, cex = 1.15)
  mtext("Bars: mean of six topic means; error bars: \u00b11 SD across topics (n = 6).",
        side = 1, outer = TRUE, line = 0.05, cex = 0.78)
  mtext("6144-D fused embeddings; each topic mean averages four matched conditions; \u0394 = 1 \u2212 cosine(reference, edited).",
        side = 1, outer = TRUE, line = 1.10, cex = 0.78)
}

png(file.path(out, "edit_manipulation_mean_bar.png"), width = 2700, height = 1950,
    res = 300, type = "cairo", bg = "white", family = "Arial", pointsize = 11)
draw_bar()
dev.off()
cairo_pdf(file.path(out, "edit_manipulation_mean_bar.pdf"), width = 9, height = 6.5,
          family = "Arial", pointsize = 11, bg = "white")
draw_bar()
dev.off()
dir.create(file.path(out, "Figures"), showWarnings = FALSE)
file.copy(file.path(out, "edit_manipulation_mean_bar.pdf"), file.path(out, "Figures", "mean_bar.pdf"), overwrite = TRUE)
png(file.path(out, "bar_preview.png"), width = 1350, height = 975,
    res = 150, type = "cairo", bg = "white", family = "Arial", pointsize = 11)
draw_bar()
dev.off()
print(result, row.names = FALSE, digits = 6)
cat("Verified against current overall statistics; exported 300 dpi PNG and Arial vector PDF.\n")
