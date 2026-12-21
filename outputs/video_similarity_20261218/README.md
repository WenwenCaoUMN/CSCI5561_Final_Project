# Current fused video similarity comparisons

The primary tables and workbooks in this directory use the current normalized
6144-D video/audio/text embedding, with equal weights for the three modalities.
All 144 videos and 10,296 distinct, unordered pairs are included. The diagonal is
one, and larger cosine values indicate greater similarity.

`all_pairs.csv` is sorted by fused cosine and includes `delta = 1 - fused_cosine`.
`fused_similarity_matrix.csv` is the full matrix. The legacy filename
`video_similarity_matrix.csv` and JSON key `matrices.video` are identical aliases
of the fused matrix. Neither represents a visual-only comparison.

`all_video_similarity.xlsx` contains the pair table, ID matrices, and video catalog.
Both matrix sheets use the same fused representation. The separately named
`video_by_video_similarity.xlsx` uses actual filenames for matrix rows and columns.
`similarity_summary.json` records the model, dimensions, source hashes, component
hashes, and recomputation time. `workbook_data.json` supplies the Excel builders
and the edit-effect analysis.

Superseded caption-repair workbook snapshots were removed after the complete
text refresh. Caption correction and generation audit reports remain in the
adjacent `caption_repairs/` and `qwen_caption_regeneration/` directories.

To reproduce, run `compute_pairwise_similarity.py`, then `build_workbook.mjs` and
`build_named_matrix.mjs` in this directory with the configured Artifact Tool Node
runtime. Recompute after changing any video, model configuration, or feature.
