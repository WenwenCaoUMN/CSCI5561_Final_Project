# Original-to-degraded video similarity changes

This analysis uses the current **6144-dimensional fused video/audio/text vectors**,
with equal weights for the three individually normalized 2048-dimensional blocks.
It compares each of the 36 original recordings against its own visual-degraded,
audio-degraded, and dual-degraded versions, giving **108 paired comparisons**.

The first figure, `Figures/degradation_by_video.pdf` and
`Figures/degradation_by_video.png`, contains six action-category panels. Within
each panel, the six x positions represent the reference recording and the five
camera/edit variants. Each point shows `1 - cosine(original, degraded)`, so larger
values indicate greater change. No values are averaged and no error bars are used.

- Light blue circles and solid lines: visual degradation.
- Medium blue triangles and dashed lines: audio degradation.
- Dark blue squares and dotted lines: visual + audio degradation.

Lines connect categorical recordings only to guide the eye. Small horizontal
offsets separate coincident points. All panels share the same y-axis scale.
The zoom/focus category follows the existing mapping of `zoom_in` and `focus`
recordings. Exact input names and both fused and component cosines are in
`original_degraded_pairs.csv`.

Source video contents, model/configuration provenance, feature dimensions,
component file hashes, fused file hashes, and vector/component consistency were
checked before export. `provenance.json` records all 144 inputs and their hashes.
This data was recomputed from the active features rather than the older saved
similarity matrices.

To reproduce from the project root:

```powershell
.\.venv\Scripts\python.exe prepare_degradation_plot_data.py
& 'C:\Program Files\R\R-4.5.2\bin\Rscript.exe' plot_degradation_by_video.R
```

## Figure 2: within-topic boxplots

`Figures/degradation_by_topic_boxplot.pdf` and the corresponding PNG show six
black-framed panels in a 2-by-3 layout, matching the existing edit-figure style.
Each panel contains three degradation boxes. Each box contains the six
original-to-degraded video-pair deltas for one topic and condition. There are
18 boxes and 108 observations. White diamonds show the means, and box center
lines show medians. Only outliers beyond the whiskers are shown as separate
points. Per-panel numeric labels, repeated legends, and grid lines are omitted.

`degradation_topic_summary.csv` records the 18 group means, sample standard
deviations, medians, Tukey hinges, whiskers, ranges, and outlier counts.

## Figure 3: overall boxplots of topic means

`Figures/degradation_overall_boxplot.pdf` and the corresponding PNG contain three
boxes, one per degradation condition. Each box contains **six topic means**;
each topic mean first averages its six video-pair deltas. Topics receive equal
weight. The boxplot distributions contain topic means, not the 108 underlying
video-pair observations. White diamonds and labels indicate the mean across six
topics. The overall figure uses one black frame and the same typography and
spacing as the previous edit-effect overview.
`degradation_overall_summary.csv` contains the numerical boxplot statistics.

Both boxplot figures use Tukey hinges for box boundaries and 1.5-IQR whiskers.
The boxplots use the existing edit palette: visual degradation is blue
(`#0072B2`), audio degradation is green (`#009E73`), and dual degradation is orange
(`#D55E00`). Both figures have the same y-axis range, Arial typography, and no
background grid or category separators. These are descriptive distributions,
not confidence intervals. Full captions are in `boxplot_captions.txt`.

## Additional figure: degradation by recording condition

`Figures/degradation_by_video_condition_boxplot.pdf` and the corresponding PNG
transpose the within-topic view into six recording-condition panels, in this
order: Original, Background music, Brightness, Camera angle, Focal length, Scene.
Each panel contains visual, audio, and dual degradation boxes; each box contains
one paired delta from each of the six action topics. There are 18 boxes and 108
paired observations, with no within-topic averaging.

Original selects each topic's reference/baseline recording. Background music
maps to `add_bgm`/`music`; Brightness to `lower_brightness`/`light`; Camera angle
to `different_angle`/`angle`; Focal length to the existing `zoom_in`/`focus`
recording group; and Scene to `different_scene`/`background`. Focal length is a
group label requested for those recordings, not a measured optical quantity.

The chart uses the same blue/green/orange palette, black frames, white mean
diamonds, common y-axis limits, Arial typography, and grid-free 2-by-3 layout
as the topic boxplot. Exact statistics are in
`degradation_video_condition_summary.csv`, and the full caption is in
`video_condition_boxplot_caption.txt`. The PNG is 4320 by 2550 pixels at 300 dpi.

To reproduce this figure:

```powershell
& 'C:\Program Files\R\R-4.5.2\bin\Rscript.exe' plot_degradation_by_video_condition.R
```

To reproduce the two boxplot figures after preparing the paired data:

```powershell
& 'C:\Program Files\R\R-4.5.2\bin\Rscript.exe' plot_degradation_boxplots.R
.\.venv\Scripts\python.exe verify_video_comparisons.py
```

All PDFs use vector graphics with Arial, and all full-size PNGs are 300 dpi.
Figure 1 is 4500 by 2850 pixels; Figure 2 is 4320 by 2550 pixels; Figure 3 is
2700 by 1950 pixels. `figure_preview.png` is the first figure's smaller preview;
the boxplot previews use the corresponding figure stem plus `_preview.png`.
`figure_caption.txt` documents the first figure. The verification script checks
all boxplot means, SDs, medians, hinges, whiskers, and counts against the original
paired data independently of R.
