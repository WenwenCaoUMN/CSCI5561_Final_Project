# Saved analysis and run reports

The active search index is in the root `embs/`, `videodesc/`, and `vcavectors/`
directories. Its current refresh provenance and validation are recorded in
`text_refresh_run.json`, `text_refresh_export.json`, and `validation_report.json`.
All 144 refreshed records passed consistency validation after import.

The folders here contain current comparison outputs and historical run snapshots:

- `video_similarity_20261218/`: current 6144-D fused similarity tables, the main
  and named-matrix workbooks, previews, and builders. These were recomputed after
  the complete text refresh. Both matrix names (`video` and `fused`) now refer to
  the same 6144-D representation. Superseded caption-repair workbook variants
  were removed after the complete text refresh.
- `edit_sensitivity_20261218/`: the three edit-effect figures and their 120 paired
  observations, recomputed from current 6144-D fused similarities. The short PDF
  names under `Figures/` are refreshed with the corresponding full-name exports.
- `degradation_sensitivity_20261220/`: original-to-degraded comparisons recomputed
  from the current 6144-D fused video/audio/text features; 108 pairs, with source
  and feature provenance, a six-panel per-video figure, within-topic boxplots,
  overall boxplots of six topic means, and six recording-condition boxplot panels
  (original, music, brightness, angle, zoom, scene). Reproduce with
  `prepare_degradation_plot_data.py`, `plot_degradation_by_video.R`, and
  `plot_degradation_boxplots.R`, and `plot_degradation_by_video_condition.R` in
  the root. Boxplot numeric summaries are saved
  alongside the paired observations.
- `semantic_diagnostics_20261218/`: keyword/semantic ranking diagnostics.
- `caption_repairs/` and `qwen_caption_regeneration/`: historical caption correction
  and generation audits, superseded by the complete text refresh.
- `text_refresh_imports/`: import validation and replacement audit.

The semantic snapshots and root
`retrieval_evaluation.json` predate the complete text refresh. Recompute them before
reporting current retrieval quality. Current video comparison plots and the main
similarity tables all use 6144-D fused video/audio/text features. After another
text refresh, recompute both the tables and all video comparison figures.

Obsolete local rollback backups were removed after validating all 144 refreshed
records. New imports create local backups that are excluded from Git. Temporary
import staging copies, CPU smoke outputs, and workbook inspection dumps are
disposable and excluded.
