# Degradation effects

Equal-weight 6144-D video/audio/text features; `variation = 1 - cosine(original, degraded)`.

36 recordings × three degradation conditions = 108 pairs. Figures are in `Figures/` as PDF and PNG.

| Figure stem | Observations |
|---|---|
| `degradation_by_video` | One point per original/degraded pair |
| `degradation_by_topic_boxplot` | Six video-pair variations per topic/condition box |
| `degradation_overall_boxplot` | Six topic means per condition box |
| `degradation_by_video_condition_boxplot` | Six topics per recording-condition box |

Boxplots: visual = blue, audio = green, dual = orange. Diamonds show means; boxes use Tukey hinges and 1.5-IQR whiskers. These are descriptive distributions.

Recording conditions: Original, Background music, Brightness, Camera angle, Zoom, Scene. Zoom groups `zoom_in`/`focus`; Scene groups `different_scene`/`background`.

`original_degraded_pairs.csv` holds observations; `degradation_*_summary.csv` holds statistics. `provenance.json` records source and feature hashes.

```powershell
python prepare_degradation_plot_data.py
Rscript plot_degradation_by_video.R
Rscript plot_degradation_boxplots.R
Rscript plot_degradation_by_video_condition.R
python verify_video_comparisons.py
```
