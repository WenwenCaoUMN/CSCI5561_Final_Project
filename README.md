# Video Content Analysis - Qwen2.5-Omni-3B

**Note.**

The generation of the code in the document is assisted by LLMs. Human check is performed for accuracy.

Text/video retrieval and recording-change analysis for 144 videos: 36 source recordings across six topics, each with three degraded versions.

| Feature | Qwen2.5-Omni extraction | Dimensions |
|---|---|---:|
| Video | Pooled native visual tokens | 2048 |
| Audio | Pooled native audio tokens | 2048 |
| Title + description | Mean final-layer text hidden states | 2048 |
| Composite | Separately normalized video/audio/text blocks | 6144 |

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

## Setup and search

```powershell
git clone https://github.com/WenwenCaoUMN/CSCI5561_Final_Project.git
cd CSCI5561_Final_Project
python -m pip install -r requirements-qwen-l4.txt -r requirements-ui.txt
```

Keep a matching CUDA PyTorch/torchvision pair. Videos, descriptions, and precomputed features are included; model weights and local caches are excluded.

| Search | Launcher | Address |
|---|---|---|
| Text-to-video | `Start_Search.cmd` | http://127.0.0.1:7860 |
| Video-to-video | `Start_Video_Search.cmd` | http://127.0.0.1:7861 |

Launchers use `.venv/Scripts/python.exe`. Alternatively run `python search_window.py --open-browser` or `python video_search_window.py --open-browser`.

- **Keyword match:** default UI mode; all query words must match the title or description. No model load.
- **Raw semantic:** cosine ranking of pooled text features; unrelated queries can return results. These features are not trained retrieval embeddings.
- **Video search:** 6144-D fused cosine; excludes the query itself. New external videos require CUDA/BF16; existing vectors need no model load.

```powershell
python search_videos.py --query "pouring water" --mode keyword --top-k 5
```

The CLI defaults to `--mode semantic_raw`. Use `--model-python` in the video UI for a separate CUDA interpreter.

## Generate in Colab L4

1. Run `python prepare_colab_bundle.py`.
2. Upload `qwen_colab/project_code.zip` and `qwen_colab/Videos.zip` to `My Drive/CSCI5561_Omni3B_Run/`.
3. Open `Run_All_Vectors_Colab.ipynb`, select an L4 GPU, and run the one-video smoke test before the full batch.
4. Download `qwen25omni3b_results.zip` and extract it into the project root. Back up existing outputs first.

- Profile: Thinker only, BF16 + SDPA; segments up to 8 s, four 224×224 frames, 16 kHz mono audio.
- On OOM, use a new output directory with `CHUNK_SECONDS = 4` or `FRAMES_PER_CHUNK = 2`.
- Local tests use fixtures and a tiny random model; full pretrained GPU inference was not tested in this checkout.

For captions/text only, use [Refresh_Text_Embeddings_Colab.ipynb](Refresh_Text_Embeddings_Colab.ipynb) and [the refresh instructions](TEXT_REFRESH_COLAB.md).

## Local generation and outputs

```powershell
python video2embeddings.py --videoname "02 Fast movement/fast_movement_baseline.mp4" --device cuda
python generate_all_vectors.py --scope all --device cuda
```

For an external query:

```powershell
python video2embeddings.py --video-path "C:\Videos\query.mp4" --title "Query video" --output-root .search_cache\queries\query --device cuda
```

Use a new output directory when changing the checkpoint, feature settings, or CPU/GPU precision. CPU inference requires `--device cpu`.

```text
embs/{video,audio,text}_<stem>.pth   # 2048-D features and provenance
videodesc/<stem>.{txt,json}         # descriptions and generation metadata
vcavectors/vca_with_text_<stem>.npy # 6144-D composite
vcavectors/vca_with_text_<stem>.json
pipeline_config.json               # pinned model and feature settings
```

Changing titles or descriptions requires refreshed text features and composites:

```powershell
python text_embeddings.py --all --device cuda
python generate_all_vectors.py --stage fuse
python generate_all_vectors.py --stage validate
```

`make_vca_vector.py --videoname <stem> --overwrite` rebuilds one composite. Keep `--without-text` and weighted ablations in separate directories.

## Comparison figures

All comparisons use equal-weight 6144-D fused features and `variation = 1 - cosine(original, compared)`. Regenerate tables and figures after any feature change.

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

R uses base graphics and Cairo. XLSX builders are in `outputs/video_similarity_20261218/`; the commands above do not rebuild workbooks.

- [Edit figures](outputs/edit_sensitivity_20261218/README.md): matched-condition means, overall edit effects, and heatmap.
- [Degradation figures](outputs/degradation_sensitivity_20261220/README.md): per-video comparisons and topic/overall/recording-condition boxplots.
- [Saved outputs](outputs/README.md): current results and historical audits. All 144 refreshed records passed consistency validation.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests do not download pretrained weights. Retrieval loading checks do not measure accuracy; generated descriptions may contain errors.

## Prepare degraded videos

Requires Python 3.11, NumPy, FFmpeg, and FFprobe.

```powershell
python degrade_modalities.py --input-dir data/original --output-dir data/degraded/final --sigma 15 --snr-db 10.000 --seed 42 --audio-tracks primary
```

| Folder | Video | Audio |
|---|---|---|
| `original/` | Source copy | Source copy |
| `visual/` | Gaussian blur, σ = 15 pixels | Stream copy |
| `audio/` | Stream copy | White noise, 10 dB SNR |
| `dual/` | Blurred | Noisy |

Outputs retain relative paths. Use `--include` for one clip and a new `--output-dir` for reruns. Arrange results in `Videos/` with unique stems and matching `video_titles.json` entries before indexing.

## Citation

```bibtex
@inproceedings{10.1145/3772318.3790311,
author = {Masood, Maleeha and Kannan, Shreya and Liu, Zikun and Vasisht, Deepak and Gupta, Indranil},
title = {Counting How the Seconds Count: Understanding TikTok Behavior via ML-driven Analysis of Video Content},
url = {https://doi.org/10.1145/3772318.3790311},
booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems},
series = {CHI '26}
}
```
