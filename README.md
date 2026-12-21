# Video Content Analysis - Qwen2.5-Omni-3B

**Note.**

The generation of the code in the document is assisted by LLMs. Human check is performed for accuracy.

This project extracts multimodal video features, supports text-to-video and
video-to-video retrieval, and measures how recording changes and modality
degradation affect video similarity. The prepared library contains 36 source
recordings across six action topics and three degraded versions of each recording,
for 144 videos in total.

The active workflow uses **Qwen/Qwen2.5-Omni-3B** for video embeddings, audio embeddings, audiovisual descriptions, and title + description text embeddings. Titles come from `video_titles.json`; degraded variants inherit original titles.

| Feature | Extraction | Dimensions |
|---|---|---:|
| Video | Native Omni visual encoder projected-token means, weighted by segment duration | 2048 |
| Audio | Native Omni audio encoder projected-token means, weighted by valid audio samples | 2048 |
| Title + description | Omni text decoder final hidden states, mean across all input tokens | 2048 |
| Composite | Separately L2-normalized blocks, video/audio/text order | 6144 |

These are pooled internal representations, **not a contrastively trained retrieval model**. Retrieval quality must be evaluated on the dataset. Concatenation does not imply that the three blocks are interchangeable in a trained shared retrieval space.

This replaces the former 1408-D CLIP/CLAP/MiniLM and 164224-D Video-LLaMA representations. Regenerate every feature; do not mix old and new outputs. The active workflow does not load CLIP, CLAP, MiniLM, BLIP, or Video-LLaMA.

## Workflow

```mermaid
flowchart TD
    A[Prepared video library: 144 videos] --> B[Decode frames and primary audio in segments]
    B --> C[Native visual and audio encoders]
    C --> D[Pool tokens within segments, then weighted averaging across segments]
    D --> E[Visual and audio vectors: 2048 dimensions each]
    B --> F[Generate audiovisual descriptions]
    F --> G[Combine title and description, then pool text decoder hidden states]
    G --> H[Text vector: 2048 dimensions]
    E --> I[L2-normalize each block and concatenate: 6144 dimensions]
    H --> I
    I --> J[Normalize for cosine comparison]
    J --> K[Video-to-video retrieval]
    J --> L[Pairwise similarities and seven comparison figures]
    H --> M[Raw semantic text-to-video retrieval with an encoded query]
    F --> N[Keyword text-to-video retrieval using titles and descriptions]
```

## Generate all 144 videos in Colab L4

To regenerate only constrained single-paragraph descriptions, title + description embeddings and fused vectors while preserving the existing native audio/video features, use [Refresh_Text_Embeddings_Colab.ipynb](Refresh_Text_Embeddings_Colab.ipynb). See [the text-refresh instructions](TEXT_REFRESH_COLAB.md) for the three upload packages, Drive resume behavior, result download and validated local import. The complete native-feature workflow below remains available separately.

The GitHub repository contains source code, the notebook, launchers, configuration, run reports, the prepared 144-video dataset, generated embeddings, and descriptions. Videos and feature files are stored directly in Git as binary files. Model weights, local environments, caches, and duplicate upload/result ZIPs are excluded.

Clone the repository to retrieve the video library and precomputed features:

```powershell
git clone https://github.com/WenwenCaoUMN/CSCI5561_Final_Project.git
cd CSCI5561_Final_Project
```

The included `embs/`, `videodesc/`, `vcavectors/`, and provenance JSON files enable existing-video search without regenerating the dataset features. Keyword text search does not load a model. New video extraction and experimental semantic text queries still require the appropriate Omni runtime and model download.

The current index contains the complete 144-video text refresh; all 144 records passed local consistency validation after import. Native video/audio files were preserved. The current video similarity tables and edit/degradation figures were recomputed after this refresh. Older semantic diagnostics, caption-repair audit reports, and the root retrieval evaluation remain historical; see [saved output notes](outputs/README.md) before interpreting their scores. Future imports create local rollback backups, excluded from Git.

1. Build the current upload packages locally:

   ```powershell
   .\.venv\Scripts\python.exe prepare_colab_bundle.py
   ```

2. Upload **`qwen_colab/project_code.zip`** and **`qwen_colab/Videos.zip`** to **My Drive/CSCI5561_Omni3B_Run/**.
3. Open **`Run_All_Vectors_Colab.ipynb`**, choose an NVIDIA L4 runtime, and run cells in order.
4. First run one complete video and inspect the recorded peak GPU memory. Then run the full 144-video cell; completed videos are reused.
5. Download **`qwen25omni3b_results.zip`** from Drive and extract it into the project root. Preserve old outputs elsewhere before extraction.

The notebook checks the bundle pipeline ID and packaged source hashes. Results persist under `results_qwen25omni3b/` in Drive. Export includes embeddings, descriptions, composites, model/config provenance, validation, memory usage, and a retrieval loading/ranking smoke report. Model weights and media caches are excluded.

The default L4 profile is **BF16 + SDPA**, processing one segment at a time. Every video is divided into contiguous balanced segments of **at most 8 seconds**, with **four chronological frames per segment, letterboxed to 224x224**, and its **16 kHz mono primary audio track**. All segments, including the end of long videos, are processed. Only the **Thinker** is loaded: audio input remains enabled, while Talker and speech output are not constructed. FlashAttention compilation is not required.

Titles are withheld from audiovisual caption generation. Omni describes visible actions/objects and audible sounds for each segment. Timestamped descriptions are joined chronologically. The complete title + description is encoded in chunks of at most 512 tokens; later text is not silently truncated.

If the smoke run encounters OOM, select a **new output directory**, reduce `CHUNK_SECONDS` to 4 and/or `FRAMES_PER_CHUNK` to 2, and repeat the smoke run. Model commit and feature settings are pinned after the first model load; incompatible settings cannot share an output directory.

**Full pretrained-model GPU inference has not been run in this CPU-only checkout.** The notebook is prepared for Colab execution; preflight thresholds are not measured memory or throughput guarantees. Automated tests use fixture vectors and a tiny randomly initialized Omni model. The two captions documented below were also regenerated locally using the pinned full pretrained Thinker on CPU in BF16.

Official references: [Qwen2.5-Omni-3B model and memory guidance](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), [Transformers model implementation](https://github.com/huggingface/transformers/tree/v4.57.6/src/transformers/models/qwen2_5_omni).

## Active files

| File | Purpose |
|---|---|
| `generate_all_vectors.py` / `omni_pipeline.py` | Batch/single-video generation, resume, fuse, validate |
| `omni_features.py` | Native audio/video features, audiovisual captions, text hidden states |
| `feature_schema.py` | Shared dimensions, extraction settings, IDs, provenance validation |
| `video2embeddings.py` | Resolve one library/uploaded video and run the same pipeline |
| `make_vca_vector.py` | Fuse validated components without model inference |
| `text_embeddings.py` | Query text encoding and refresh title/description embeddings |
| `prepare_colab_bundle.py` | Rebuild upload ZIPs and their manifests |
| `Run_All_Vectors_Colab.ipynb` | L4 preflight, installation, smoke/full runs, validation, export |
| `search_window.py` / `search_videos.py` | Browser and CLI text-to-video retrieval |
| `video_search_window.py` / `video_similarity.py` | Browser video-to-video retrieval and validated cosine ranking |
| `compute_pairwise_similarity.py` | Export current fused similarity matrices and all unique video pairs |
| `prepare_edit_plot_data.py` / `prepare_degradation_plot_data.py` | Prepare paired observations and analysis provenance |
| `plot_edit_*.R` / `plot_degradation_*.R` | Render the seven comparison figures as PDF, PNG, and previews |
| `verify_video_comparisons.py` | Check comparisons, summaries, figure copies, and exported workbook values |

Run `prepare_colab_bundle.py` to refresh all three delivery files in `qwen_colab/`, including the notebook. The root notebook is the editable source; the copy in `qwen_colab/` is the generated delivery copy.

## Standalone generation

Use a Python environment with a matching CUDA PyTorch/torchvision pair. Requirements deliberately preserve those environment-provided packages:

```powershell
python -m pip install -r requirements-qwen-l4.txt
python video2embeddings.py --videoname "02 Fast movement/fast_movement_baseline.mp4" --device cuda
python generate_all_vectors.py --scope all --device cuda
```

Process an uploaded query in its own output directory:

```powershell
python video2embeddings.py --video-path "C:\Videos\query.mp4" --title "Query video" --output-root .search_cache\queries\query --device cuda
```

The CLI reuses saved output settings by default. Explicitly changing settings or CPU/GPU precision requires a new output directory. CPU requires explicit `--device cpu` and is slow. Media decoding, missing primary audio, and inference failures stop processing; no synthetic embeddings replace failed outputs.

## Output format and freshness

```text
embs/video_<stem>.pth                 # normalized 2048-D native visual feature + provenance
embs/audio_<stem>.pth                 # normalized 2048-D native audio feature + provenance
embs/text_<stem>.pth                  # normalized 2048-D text feature + search metadata
videodesc/<stem>.txt                  # timestamped audiovisual descriptions
videodesc/<stem>.json                 # description provenance and segment text
vcavectors/vca_with_text_<stem>.npy    # 6144-D video/audio/text concatenation
vcavectors/vca_with_text_<stem>.json   # source/model/config/vector/component hashes
pipeline_config.json                 # pinned model commit and feature definition
```

Text payloads include `filename`, `video_path`, title, description, combined text, source SHA-256, model revision, pipeline ID, and feature signature. Both text and video search consume this same format. Library video paths are project-relative for Colab-to-local portability.

Caches check source content, model revision, extraction settings, title, and description. Composite sidecars hash the exact vector and component files. Search rejects legacy, stale, or mixed feature definitions. Changing a title refreshes text and composite features while reusing audiovisual features and captions.

Rebuild a composite without inference:

```powershell
python make_vca_vector.py --videoname pouring_water_reference_video --overwrite
```

The optional `--without-text` baseline is 4096-D (`--keep-2d`: 2x2048). `--text-weight` supports ablations. Keep ablation outputs in separate directories; video search accepts only the equal-weight 6144-D representation.

Video-to-video similarity tables and all edit/degradation comparison figures use
the same equal-weight **6144-D fused embedding**. Run `compute_pairwise_similarity.py`
to refresh the tables, then `prepare_edit_plot_data.py` and the three `plot_edit_*.R`
scripts to refresh the edit figures. Original-to-degraded figures use
`prepare_degradation_plot_data.py`, `plot_degradation_by_video.R`, and
`plot_degradation_boxplots.R` (within-topic distributions and overall topic means),
plus `plot_degradation_by_video_condition.R` (recording-condition distributions). Regenerate
these comparisons after changing any component, including the text embeddings.
Text-query retrieval continues to compare 2048-D text embeddings.

Refresh text after editing titles, using the pinned model and validated Omni captions:

```powershell
python text_embeddings.py --all --device cuda
python generate_all_vectors.py --stage fuse
python generate_all_vectors.py --stage validate
```

## Search

Install UI dependencies in addition to the model runtime dependencies:

```powershell
python -m pip install -r requirements-ui.txt
```

- **Video search:** `Start_Video_Search.cmd` or `python video_search_window.py --open-browser`; open http://127.0.0.1:7861. Library/uploaded MP4/MOV queries use the 6144-D composite. Choose originals or all videos; the query itself is excluded.
- **Text search:** `Start_Search.cmd` or `python search_window.py --open-browser`; open http://127.0.0.1:7860. Two modes are available. The default **Keyword match** mode requires all query words to appear in the title or description, gives title matches higher priority, and returns no results when nothing matches. It does not load a model. **Raw semantic (baseline)** ranks each video's saved title + description embedding by cosine similarity to the query embedding, without keyword scoring or a minimum relevance threshold. Originals and degraded variants are ranked independently; multiple versions of the same source can appear in the results. Missing description features use a labeled, memory-only title fallback in raw semantic mode.
- **CLI:** `python search_videos.py --query "pouring water" --top-k 5`. The default is `--mode semantic_raw`; `--mode keyword` does not load a model.

Text semantic queries load only the original Omni text decoder and tokenizer in BF16, using the same checkpoint and pooling as the indexed text features. Audio/video encoders and their processors are not loaded for text queries. First-load time, host memory use, and CPU latency remain substantially greater than MiniLM. Install `requirements-ui.txt` in addition to PyTorch/Transformers to include Accelerate. Existing video vectors can be ranked without loading the model. New uploaded video extraction requires CUDA/BF16. The UI checks its interpreter before advertising extraction availability; use `--model-python` for a separate CUDA environment. Uploaded queries inherit the library's pinned configuration.

MOV previews and posters are cached for browser playback; original media are preserved.

## Reproduce the comparison figures

Use the current video library, embeddings, descriptions, fused vectors, manifest,
and pipeline configuration together. Python prepares the comparisons; R renders
the figures using base R and Cairo graphics. Make `Rscript` available on `PATH`
or call it using its installed absolute path.

Run these commands from the project root:

```powershell
python compute_pairwise_similarity.py
python prepare_edit_plot_data.py
Rscript plot_edit_sensitivity.R
Rscript plot_edit_bar.R
Rscript plot_edit_heatmap.R
python prepare_degradation_plot_data.py
Rscript plot_degradation_by_video.R
Rscript plot_degradation_boxplots.R
Rscript plot_degradation_by_video_condition.R
python verify_video_comparisons.py
```

All video comparison figures use equal-weight **6144-D fused embeddings** and
define **variation = 1 - cosine(original, compared video)**. Larger values mean
a larger change in the representation. CSV column names retain `delta` and
`mean_delta` for compatibility; figure labels use `Variation` or `Mean variation`.

| Figure | What it summarizes | Output folder |
|---|---|---|
| Edit effects by topic | Six topic panels; means and sample SD over four matched conditions for each recording edit | `outputs/edit_sensitivity_20261218/` |
| Overall edit effects | Mean of six topic means by edit; error bars show SD across topics | `outputs/edit_sensitivity_20261218/` |
| Edit heatmap | Six topics by five edits, plus the overall mean row | `outputs/edit_sensitivity_20261218/` |
| Degradation by video | Each source recording compared with its visual, audio, and dual degraded versions; 108 pairs | `outputs/degradation_sensitivity_20261220/` |
| Degradation by topic | Six topic panels; each box contains six paired variations | `outputs/degradation_sensitivity_20261220/` |
| Overall degradation | Three boxes; each contains six within-topic means | `outputs/degradation_sensitivity_20261220/` |
| Degradation by recording condition | Six panels: Original, Background music, Brightness, Camera angle, Zoom, Scene; each box contains six topics | `outputs/degradation_sensitivity_20261220/` |

The Python preparation scripts check source and feature provenance. The
verification script also checks the saved workbook values; the commands above
regenerate comparison data and figures, and do not rebuild the XLSX workbooks.
See the [edit analysis notes](outputs/edit_sensitivity_20261218/README.md) and
[degradation analysis notes](outputs/degradation_sensitivity_20261220/README.md)
for pairing details and interpretation.

## Verification and interpretation

```powershell
python -m unittest discover -s tests -v
```

Tests need PyTorch/Transformers, Flask, and media dependencies, but do not download pretrained weights. A tiny random Omni exercises actual native encoder interfaces. Fixture vectors are confined to tests.

Titles containing experimental conditions are human metadata, not evidence of model detection. Descriptions can omit or misstate details. The notebook's retrieval smoke check proves loading/ranking, not task accuracy. Evaluate original-versus-degraded retrieval and modality ablations before drawing conclusions.

The imported text index contains strongly similar vectors and many descriptions have generated dialogue continuations. Raw decoder pooling is not a trained text retrieval space. `--mode semantic_raw` directly uses these pooled embeddings, so unrelated queries can still return videos and ranking quality can be poor. `--mode keyword` instead requires all query words to match existing titles or descriptions. The offline `evaluate_text_calibration.py` diagnostic compares raw and calibrated text embeddings on six action queries and twelve additional English paraphrases, writing `outputs/semantic_diagnostics_20261218/calibration_evaluation.json`. This is not a general retrieval benchmark; older saved diagnostics are historical snapshots.

Before the complete text refresh, two imported captions (`crumpling_paper_add_bgm_vis_d` and `crumpling_paper_add_bgm_vis_aud_d`) contained Chinese dialogue continuations and an unsupported cat description. Following an initial assistant-reviewed correction, these two captions were replaced again with **Qwen2.5-Omni-3B audiovisual generations**, using the same pinned checkpoint, BF16 CPU inference, original video frames and primary audio. Assistant-authored descriptions were not supplied as input or fallback. The historical run audit preserves raw model outputs and generated token IDs. `regenerate_qwen_captions.py --apply` stages model outputs, text embeddings and fused vectors, preserves native video/audio features, and backs up replaced files. These earlier correction runs are historical records; the current captions and text features come from the complete refresh documented above.

Caption generation now requests a single English caption, sets explicit EOS/role stopping conditions, and rejects empty, CJK or question-like outputs with one model retry. `Human:` is ordinary generated dialogue text, so `skip_special_tokens=True` alone does not remove it. In the local Transformers 4.57.6 runtime, passing `use_audio_in_video` only at the top level while also supplying nested video kwargs resulted in zero audio placeholder tokens; it is now set inside `videos_kwargs`, and generation requires both video and audio placeholders. The generation policy ID and actual prompts/stops are audited separately from the preserved native feature definition. Existing cached captions are not silently rewritten.

## Prepare the modality degradation dataset

This preprocessing utility uses the separate data/original and data/degraded layouts described below. The Omni generation/search workflow consumes the prepared Videos/ library with unique video stems and matching entries in video_titles.json; arrange preprocessing outputs accordingly before indexing.

`degrade_modalities.py` runs on the CPU and uses Python 3.11, NumPy, FFmpeg,
and FFprobe. Activate the project Conda environment if it already exists.
The following commands create and activate it on a fresh macOS setup.

```bash
conda create -n csci5561-final-project -c conda-forge python=3.11 numpy 'ffmpeg=*=gpl*'
conda activate csci5561-final-project
```

Run the following command from the repository root to prepare the full
dataset. The script scans `data/original/` recursively for MOV and MP4 files
and writes four versions of each clip to `data/degraded/final/`.

```bash
python degrade_modalities.py \
  --input-dir data/original --output-dir data/degraded/final \
  --sigma 15 --snr-db 10.000 --seed 42 --audio-tracks primary
```

Each condition preserves the source's relative path, including its category
folder and filename. For example,
`data/degraded/final/visual/03 Typing/00_Reference_video.MOV` is the
visual-only version of the typing reference clip.

| Condition folder | Video | Audio |
| --- | --- | --- |
| `original/` | Byte-for-byte file copy | Byte-for-byte file copy |
| `visual/` | Gaussian blur with σ = 15 source pixels | All source audio tracks stream-copied |
| `audio/` | Source video stream-copied | Gaussian white noise at 10.000 dB SNR |
| `dual/` | Same stream as `visual/` | Same stream as `audio/` |

The approved settings above are also the script defaults. Noise is scaled
against the RMS level of the decoded primary track and saved as 24-bit Apple
Lossless audio (ALAC). If a mix would clip, the signal and noise receive the
same gain. Seed 42 and the clip's relative path determine its noise, so a
clip processed on its own gets the same noise as it does in a batch.
The visual encoder preserves source dimensions, frame timing, and rotation.
Blurred Dolby Vision clips use the original HLG base-layer color encoding
without the Dolby Vision dynamic metadata. Generated conditions carry the
video and audio tracks. The original copy also retains ancillary camera tracks.

The project MOV files have a default stereo track and an alternate Apple
Spatial Audio (APAC) track. The approved `--audio-tracks primary` setting
uses the default stereo track for `audio/` and `dual/`. The FFmpeg build
can copy the APAC track into `visual/` but cannot decode it for noise mixing.
In the final dataset, APAC padding increased the visual-only container
duration by up to 20.633 ms.
For camera edit lists that trim part of the last frame, the video track
endpoint can round by one source clock tick. The script checks the
presentation timestamp of every video frame.

Use `--include` with a relative path to rerun a specific clip, and select a new
`--output-dir` if its outputs already exist. The script refuses to replace
existing files. Check the per-run
`processing-*.log` in the output directory for duration, measured SNR,
stream-copy checks, and failures. Failed clips are reported individually and
the command exits nonzero if any fail.

The final dataset contains 36 clips across six categories, with 36 files
per condition. The verification logs in `data/degraded/final/` cover source
checksums, copied packets, decoded streams, and media loading. The local macOS
Decord compatibility build returned different frames at some sparse seeks
for 12 audio-only MOV clips. Sequential FFmpeg decoding produced identical
frames for each original and audio-only pair.

## Citation

If you use the original repository or its pipeline, please cite:

```bibtex
@inproceedings{10.1145/3772318.3790311,
author = {Masood, Maleeha and Kannan, Shreya and Liu, Zikun and Vasisht, Deepak and Gupta, Indranil},
title = {Counting How the Seconds Count: Understanding TikTok Behavior via ML-driven Analysis of Video Content},
url = {https://doi.org/10.1145/3772318.3790311},
booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems},
series = {CHI '26}
}
```
