# Edit effects

Equal-weight 6144-D video/audio/text features; `variation = 1 - cosine(baseline, edited)`, paired within the same degradation condition.

Six topics × five edits × four conditions = 120 pairs.

| Figure | Statistic |
|---|---|
| `Figures/mean_sd.pdf` | Topic/edit mean ± sample SD across four matched conditions |
| `Figures/mean_bar.pdf` | Mean ± sample SD across six topic means |
| `Figures/heatmap.pdf` | Topic/edit means and overall mean by edit |

SD bars are descriptive; conditions are related observations. Full-name PDF/PNG exports contain the same figures.

`provenance.json` records source hashes and recomputation time.

```powershell
python compute_pairwise_similarity.py
python prepare_edit_plot_data.py
Rscript plot_edit_sensitivity.R
Rscript plot_edit_bar.R
Rscript plot_edit_heatmap.R
python verify_video_comparisons.py
```
