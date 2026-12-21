# Saved outputs

The current search index is in `embs/`, `videodesc/`, and `vcavectors/`. All 144 refreshed records passed validation.

| Folder | Contents |
|---|---|
| `video_similarity_20261218/` | Current 6144-D tables, workbooks, and builders |
| `edit_sensitivity_20261218/` | Three edit figures and 120 matched pairs |
| `degradation_sensitivity_20261220/` | Four degradation figures and 108 pairs |
| `semantic_diagnostics_20261218/` | Historical retrieval diagnostics |
| `caption_repairs/`, `qwen_caption_regeneration/` | Historical caption audits |
| `text_refresh_imports/` | Import audit |

Root `text_refresh_run.json`, `text_refresh_export.json`, and `validation_report.json` record the current refresh.

Semantic diagnostics and root `retrieval_evaluation.json` predate the refresh. Recompute them before reporting retrieval quality.

Regenerate current tables and figures after feature changes. Obsolete workbooks and local backups were removed; future import backups are excluded from Git.
