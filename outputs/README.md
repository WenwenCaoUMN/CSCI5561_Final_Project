# Saved analysis and run reports

The active search index is in the root `embs/`, `videodesc/`, and `vcavectors/`
directories. Its current refresh provenance and validation are recorded in
`text_refresh_run.json`, `text_refresh_export.json`, and `validation_report.json`.
All 144 refreshed records passed consistency validation after import.

The dated folders here contain saved analysis snapshots:

- `video_similarity_20261218/`: similarity tables, workbooks, previews, and builders.
- `edit_sensitivity_20261218/`: plots and data derived from the similarity snapshot.
- `semantic_diagnostics_20261218/`: keyword/semantic ranking diagnostics.
- `caption_repairs/` and `qwen_caption_regeneration/`: historical caption correction
  and generation audits, superseded by the complete text refresh.
- `text_refresh_imports/`: import validation and replacement audit.

The similarity and semantic snapshots, and the root `retrieval_evaluation.json`,
predate the complete text refresh. Recompute them before reporting current text or
fused retrieval quality. Native video/audio features were preserved by the refresh.

Local rollback backups are excluded from Git. Temporary import staging copies,
CPU smoke outputs, and workbook inspection dumps are disposable and excluded.
