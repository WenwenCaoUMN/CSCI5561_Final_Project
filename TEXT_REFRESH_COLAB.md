# Refresh Title + Description Embeddings in Colab

This workflow uses the existing Qwen2.5-Omni-3B checkpoint to regenerate single-paragraph English captions for all 144 videos, then encode each title plus its final caption.
Existing video/audio embedding files are preserved byte for byte. Fused vectors are rebuilt with the refreshed text embeddings.

## Upload and Run

Upload these three files from `qwen_colab/` to `My Drive/CSCI5561_Omni3B_Run/` in Google Drive:

- `project_code.zip`: current source code.
- `Videos.zip`: all 144 videos; an existing matching package can be reused.
- `native_av_inputs.zip`: existing video/audio embeddings, configuration, titles, and input checksums.

Open `Refresh_Text_Embeddings_Colab.ipynb`, select an L4 GPU, and run cells in order:

1. Check GPU resources, mount Drive, extract packages, and verify input/code hashes.
2. Install dependencies while retaining Colab's CUDA PyTorch/torchvision.
3. Process one video first and inspect its final caption and GPU memory report.
4. Process all 144 videos. Results and completion markers persist in Drive for resume.
5. Once all outputs pass validation, download `qwen25omni3b_text_refresh.zip`; a copy is also saved in Drive.

Results are stored in `results_text_refresh_single_paragraph_v1/`. Use a new output directory if inputs, titles, checkpoint, or generation policy change.

## Output Constraints

- The model returns one English paragraph without questions, offers of help, speaker labels, or further dialogue.
- Segment captions are summarized into one final paragraph by the same Qwen model. Original segment outputs are retained for inspection.
- Role boundaries such as `Human:` trigger stopping/truncation. Empty outputs, CJK text, questions, or conversational boilerplate trigger a model retry; persistent failures raise an error.
- `Title: ...\nDescription: ...` is encoded only after cleanup, summarization, and validation.
- Text remains 2048-D with the existing pooling and L2 normalization. Fusion remains 6144-D in video/audio/text order.
- Model failures have no assistant-authored or silent template fallback.

## Import Locally

Drag the downloaded ZIP onto `Import_Text_Refresh.cmd` in the project root, or run:

```powershell
.\.venv\Scripts\python.exe import_text_refresh.py "C:\path\qwen25omni3b_text_refresh.zip" --dry-run
.\.venv\Scripts\python.exe import_text_refresh.py "C:\path\qwen25omni3b_text_refresh.zip"
```

The importer does not load a model. It verifies downloaded file hashes, matching local videos/titles/checkpoint/native features, and consistency of refreshed captions, text embeddings, and fused vectors.
Original files are backed up in `outputs/text_refresh_imports/<timestamp>/backup/`. Failed replacements are rolled back. Refresh the local search page after import.

Video-to-video similarity tables and all edit/degradation figures use 6144-D fused video/audio/text embeddings. After a text refresh, recompute the pairwise tables and regenerate all related figures, because their text component has changed. Earlier saved workbook variants remain historical snapshots.
Output constraints reduce dialogue contamination but do not guarantee factual accuracy or turn decoder features into trained semantic retrieval embeddings.
