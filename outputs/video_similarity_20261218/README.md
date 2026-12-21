# Fused video similarity

Current equal-weight 6144-D video/audio/text features: 144 videos and 10,296 unique pairs.

| File | Contents |
|---|---|
| `all_pairs.csv` | Pairs sorted by fused cosine; `delta = 1 - cosine` |
| `fused_similarity_matrix.csv` | Full cosine matrix |
| `video_similarity_matrix.csv` | Alias of the fused matrix |
| `all_video_similarity.xlsx` | Pair table, ID matrices, and catalog |
| `video_by_video_similarity.xlsx` | Matrix labeled with filenames |
| `workbook_data.json` | Builder and edit-analysis input |
| `similarity_summary.json` | Model, dimensions, hashes, and timestamp |

Both workbook matrices and `matrices.video` use fused features.

Rebuild with `compute_pairwise_similarity.py`, then this folder's `build_workbook.mjs` and `build_named_matrix.mjs` using the Artifact Tool Node runtime.
