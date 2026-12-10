# Video Content Analysis

This repository contains the video content analysis pipeline from our CHI ’26 paper:

**Counting How the Seconds Count: Understanding Algorithm–User Interplay in TikTok via ML-driven Analysis of Video Content** — **[Paper](https://maleehamasood.github.io/content/papers/chi-226-arxiv.pdf)** | **[Slides](https://maleehamasood.github.io/content/CHI26-TikTokTalk.pdf)** | **[Talk](https://drive.google.com/file/d/1BCLF060gFvyIetVgKeds6Rendz6tmAUI/view)**

## Overview

```text
TikTok Videos
      ↓
Extract Video + Audio Embeddings
      ↓
Generate VCA Vectors
      ↓
Downstream Analysis
```

This pipeline uses **[Video-LLaMA](https://github.com/DAMO-NLP-SG/Video-LLaMA)** to extract multimodal video and audio embeddings from TikTok videos.

## Prepare the modality degradation dataset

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

## Extract Video + Audio Embeddings

### Setup

Clone Video-LLaMA and create output directories:

```bash
git clone https://github.com/DAMO-NLP-SG/Video-LLaMA.git
cd Video-LLaMA

mkdir -p embs
mkdir -p videodesc
mkdir -p vcavectors
```

### Install Conda

```bash
MINICONDA3=Miniconda3-py37_4.9.2-Linux-x86_64.sh

wget -nc https://repo.continuum.io/miniconda/$MINICONDA3 -P ~/Downloads
chmod +x ~/Downloads/$MINICONDA3
~/Downloads/$MINICONDA3 -bf

source ~/miniconda3/bin/activate base
```

### Install Dependencies

```bash
sudo apt update
sudo apt install ffmpeg
sudo apt install ubuntu-drivers-common
sudo apt install nvidia-cuda-toolkit
sudo apt install git-lfs
```

Create and activate the Video-LLaMA environment:

```bash
conda env create -f environment.yml
conda activate videollama
```

Install PyTorch:

```bash
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia
```

If needed, install the CUDA 11.8 PyTorch wheels explicitly:

```bash
pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu118
```

### Download Video-LLaMA Checkpoints

```bash
git clone https://huggingface.co/DAMO-NLP-SG/Video-LLaMA-2-7B-Finetuned
```

### Required Code Fixes

Depending on your environment, you may need to patch `pytorchvideo`:

```bash
vim /home/maleeha2/miniconda3/envs/videollama/lib/python3.9/site-packages/pytorchvideo/transforms/augmentations.py
```

Remove `_tensor` from the imports.

### Replace Required Files

After cloning Video-LLaMA, replace the following files in the Video-LLaMA repository with the versions provided in this repository:

```text
eval_configs/video_llama_eval_withaudio.yaml
video_llama/conversation/conversation_video.py
```

Then copy the embedding extraction script into the root of the Video-LLaMA repository:

```bash
cp video2embeddings.py /path/to/Video-LLaMA/
```

After this step, `video2embeddings.py` should be located at:

```text
Video-LLaMA/video2embeddings.py
```

<!-- ## TikTok Videos

TikTok videos can be downloaded using the following URL format:

```text
https://www.tiktok.com/share/video/{video_id}
```

Replace `{video_id}` with the TikTok video ID.

Example:

```text
https://www.tiktok.com/share/video/7313716511095442693
``` -->

### Run Embedding Extraction

Run the embedding extraction script with a TikTok video ID:

```bash
python video2embeddings.py \
  --cfg-path eval_configs/video_llama_eval_withaudio.yaml \
  --model_type llama_v2 \
  --gpu-id 0 \
  --videoname {video_id}
```
Replace `{video_id}` with a 19-digit TikTok video ID.

Example:

```bash
python video2embeddings.py \
  --cfg-path eval_configs/video_llama_eval_withaudio.yaml \
  --model_type llama_v2 \
  --gpu-id 0 \
  --videoname 7636001733549870369
```

The generated embeddings are saved under:

```text
embs/
```

Video-LLaMA's response to "What is happening in the video?" is saved under:

```text
videodesc/
```

### Embedding Dimensions

For each TikTok video, the pipeline extracts both video and audio embeddings.

```text
Video embedding shape: torch.Size([1, 32, 4096])
Audio embedding shape: torch.Size([1, 8, 4096])
```

## Generate VCA Vectors

After generating the audio and video embeddings, concatenate them into a single VCA vector:

```bash
python make_vca_vector.py --videoname {video_id}
```
The output is saved as:

```text
vcavectors/vca_{video_id}.npy
```

The generated **Video Content Analysis (VCA)** vectors can be used for:

- Content clustering
- Feed diversity analysis
- Temporal behavior analysis
- Similarity search
- User-interest modeling
- Recommendation system analysis

## Citation

If you use this repository or build upon this pipeline, please cite:

```bibtex
@inproceedings{10.1145/3772318.3790311,
author = {Masood, Maleeha and Kannan, Shreya and Liu, Zikun and Vasisht, Deepak and Gupta, Indranil},
title = {Counting How the Seconds Count: Understanding TikTok Behavior via ML-driven Analysis of Video Content},
url = {https://doi.org/10.1145/3772318.3790311},
booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems},
series = {CHI '26}
}
```
