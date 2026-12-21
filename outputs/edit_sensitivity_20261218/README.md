# Edit effects using 6144-D fused video embeddings

All three figures were recomputed from the active equal-weight video/audio/text
embeddings. Each 2048-D component is normalized separately, concatenated into a
6144-D vector, and the fused vector is normalized before cosine comparison.

For each topic and edit, the original baseline recording is compared with the edited
recording under the same condition: original, visual degraded, audio degraded,
or dual degraded. `delta = 1 - cosine(original, edited)`, where original denotes
the baseline recording under the same condition. There are 120 pairs,
covering six topics, five edits, and four matched conditions.

- `Figures/mean_sd.pdf`: six panels; each point averages the four conditions for
  one topic/edit. Error bars show sample SD across these related conditions.
- `Figures/mean_bar.pdf`: five edit means, each averaging the six topic means.
  Error bars show sample SD across topics (n = 6).
- `Figures/heatmap.pdf`: the 30 topic/edit means, plus the overall mean by edit.

The full-name PDF/PNG exports in this directory contain the same updated figures.
`provenance.json` identifies the source similarity data and the observation hash.
The folder name is retained for existing links; the provenance records the actual
recomputation time. These figures now include changes in audio and generated
title/description features, as well as visual changes.

To reproduce, run `compute_pairwise_similarity.py`, `prepare_edit_plot_data.py`,
then `plot_edit_sensitivity.R`, `plot_edit_bar.R`, and `plot_edit_heatmap.R` from
the project root. The R scripts verify 6144-D input metadata and refresh the short
PDF names automatically.

After exporting the workbooks, `verify_video_comparisons.py` independently checks
the entire matrix against current fused files, every pair and plotted statistic,
both saved workbook matrices, and the short/full PDF copy consistency.
