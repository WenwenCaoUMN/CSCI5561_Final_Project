# Refresh captions and text embeddings in Colab

Refresh all 144 captions, 2048-D title/description features, and 6144-D fused vectors. Existing native video/audio features are reused.

## Upload and run

Run `python prepare_colab_bundle.py`, then upload these files to `My Drive/CSCI5561_Omni3B_Run/`:

- `qwen_colab/project_code.zip`
- `qwen_colab/Videos.zip`
- `qwen_colab/native_av_inputs.zip`

Open `Refresh_Text_Embeddings_Colab.ipynb` with an L4 GPU:

1. Run setup and dependency installation; retain Colab's CUDA PyTorch/torchvision.
2. Test one video and inspect its caption and peak memory.
3. Process all 144 videos, then validate and download `qwen25omni3b_text_refresh.zip`.

Results persist in Drive under `results_text_refresh_single_paragraph_v1/`. Rerun setup and the batch cell to resume. Changed inputs or policy require a new output directory.

Captions must be one English paragraph without dialogue or questions. Persistent generation failures stop the run.

## Import locally

Drag the ZIP onto `Import_Text_Refresh.cmd`, or run:

```powershell
.\.venv\Scripts\python.exe import_text_refresh.py "C:\path\qwen25omni3b_text_refresh.zip" --dry-run
.\.venv\Scripts\python.exe import_text_refresh.py "C:\path\qwen25omni3b_text_refresh.zip"
```

Import validates hashes and local inputs, backs up replaced files, and rolls back failures. Refresh the search page afterward.

Regenerate similarity tables and comparison figures after import; see [README.md](README.md#comparison-figures).
