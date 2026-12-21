"""Build the dedicated Colab notebook without running model inference."""
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
cells = []


def markdown(text):
    cells.append(dict(cell_type="markdown", metadata={}, source=textwrap.dedent(text).strip().splitlines(keepends=True)))


def code(text):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=textwrap.dedent(text).strip().splitlines(keepends=True)))


markdown("""
# Qwen2.5-Omni: Refresh Captions and Text Embeddings

Refresh 144 captions and title/description embeddings; reuse native video/audio features.

- Text: 2048-D; fused video/audio/text: 6144-D.
- Captions: one English paragraph without dialogue or questions.

Upload `project_code.zip`, `Videos.zip`, and `native_av_inputs.zip` to **My Drive/CSCI5561_Omni3B_Run/**.
Select an **L4 GPU** and run cells in order, starting with the one-video test.

Full pretrained GPU inference has not been tested locally.
""")
code("""
import os, sys, json, shutil, subprocess, zipfile, hashlib
from pathlib import Path, PurePosixPath
import torch, psutil

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError('Select a BF16-capable GPU; L4 is recommended.')
gpu = torch.cuda.get_device_properties(0)
print('GPU:', gpu.name, 'VRAM GiB:', round(gpu.total_memory/1024**3, 1))
if gpu.total_memory/1024**3 < 20:
    raise RuntimeError('This profile requires at least 20 GiB VRAM. Select an L4-class runtime.')
if psutil.virtual_memory().available/1024**3 < 8 or shutil.disk_usage('/content').free/1024**3 < 30:
    raise RuntimeError('At least 8 GiB available host RAM and 30 GiB free disk are required.')
""")
code("""
from google.colab import drive
drive.mount('/content/drive')
RUN_DIR = Path('/content/drive/MyDrive/CSCI5561_Omni3B_Run')
WORK = Path('/content/CSCI5561_Text_Refresh_Project')
# Use a separate output directory for the single-paragraph caption policy.
OUT = RUN_DIR / 'results_text_refresh_single_paragraph_v1'
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
os.environ['HF_HOME'] = '/content/model_cache/huggingface'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def extract_checked(path, destination):
    with zipfile.ZipFile(path) as archive:
        seen = set()
        for item in archive.infolist():
            name = item.filename
            p = PurePosixPath(name)
            if ('\\\\' in name or ':' in name or p.is_absolute() or '..' in p.parts
                    or name.casefold() in seen or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f'Unsafe ZIP entry: {name}')
            if not (destination/name).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Unsafe ZIP entry: {name}')
            seen.add(name.casefold())
        archive.extractall(destination)

for name in ('project_code.zip', 'Videos.zip', 'native_av_inputs.zip'):
    source = RUN_DIR / name
    if not source.is_file():
        raise FileNotFoundError(f'Upload {source} before continuing.')
    extract_checked(source, WORK)
bundle = json.loads((WORK/'code_manifest.json').read_text())
assert bundle['pipeline_id'] == 'qwen25omni3b_native_av_text_v1'
assert bundle.get('text_refresh_policy_id') == 'qwen25omni_title_description_single_paragraph_v1', 'Rebuild project_code.zip.'
for name, expected in bundle['code_sha256'].items():
    assert hashlib.sha256((WORK/name).read_bytes()).hexdigest() == expected, name
assert len(list((WORK/'embs').glob('video_*.pth'))) == 144
assert len(list((WORK/'embs').glob('audio_*.pth'))) == 144
print('Inputs prepared. Output directory:', OUT)
""")
markdown("""
## Install Dependencies and Verify Inputs

Keep Colab's CUDA PyTorch/torchvision. Changed inputs or generation policy require a new `OUT` directory.
""")
code("""
def run(command):
    print(' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=WORK, env=os.environ.copy(), check=True)

run([sys.executable, '-m', 'pip', 'install', '-q', '-r', WORK/'requirements-qwen-l4.txt'])
run([sys.executable, '-c', 'import torch, torchvision, transformers; '
     'assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); '
     'print(torch.__version__, torchvision.__version__, transformers.__version__)'])
run([sys.executable, '-c',
     "import json; from pathlib import Path; from text_refresh_common import build_inputs; "
     "actual=build_inputs(Path('.')); expected=json.loads(Path('native_av_manifest.json').read_text()); "
     "assert actual==expected, 'Native input package does not match videos/config/titles'; "
     "assert actual['count']==144; print('Validated all 144 input records')"])
COMMAND = [sys.executable, '-u', WORK/'refresh_text_features.py',
           '--project-dir', WORK, '--output-dir', OUT, '--device', 'cuda']
run(COMMAND + ['--stage', 'inputs'])
""")
markdown("""
## Run One Video First

Inspect the caption and peak GPU memory. On OOM, use a larger GPU without changing the native feature definition.
""")
code("""
run(COMMAND + ['--limit', 1])
report = json.loads((OUT/'validation_report.json').read_text())
assert report['expected'] == report['passed'] == 1 and report['failed'] == 0
inputs = json.loads((OUT/'input_manifest.json').read_text())['videos']
stem = inputs[0]['stem']
print('Final paragraph:', (OUT/'videodesc'/f'{stem}.txt').read_text())
print((OUT/'runtime_report.json').read_text())
""")
markdown("""
## Process All 144 Videos

After a disconnect, rerun setup and this cell. Validated Drive outputs are reused.
""")
code("""
run(COMMAND)
report = json.loads((OUT/'validation_report.json').read_text())
assert report['expected'] == report['passed'] == 144 and report['failed'] == 0
assert report['dimensions'] == {'video': 2048, 'audio': 2048, 'text': 2048, 'fused': 6144}
print({key: report[key] for key in ('expected','passed','failed','dimensions')})
""")
markdown("""
## Validate and Download

Export requires all 144 records to pass. The ZIP contains refreshed captions, text/fused features, and run records.
""")
code("""
run(COMMAND + ['--stage', 'validate'])
local_zip = Path('/content/qwen25omni3b_text_refresh.zip')
run(COMMAND + ['--stage', 'export', '--zip-path', local_zip])
drive_zip = RUN_DIR / local_zip.name
shutil.copy2(local_zip, drive_zip)
assert hashlib.sha256(local_zip.read_bytes()).hexdigest() == hashlib.sha256(drive_zip.read_bytes()).hexdigest()
print('Drive backup:', drive_zip, 'MiB:', round(local_zip.stat().st_size/1024**2, 2))
from google.colab import files
files.download(str(local_zip))
""")
markdown("""
## Import Locally

Drag the ZIP onto `Import_Text_Refresh.cmd`, or run:

```powershell
.\\.venv\\Scripts\\python.exe import_text_refresh.py "C:\\path\\qwen25omni3b_text_refresh.zip" --dry-run
.\\.venv\\Scripts\\python.exe import_text_refresh.py "C:\\path\\qwen25omni3b_text_refresh.zip"
```

Import validates inputs and backs up replaced files. Refresh the search page and regenerate similarity tables and figures afterward.
""")

for i, cell in enumerate(cells):
    cell["id"] = f"text-refresh-{i:02d}"
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(accelerator="GPU", colab=dict(provenance=[]),
                              kernelspec=dict(display_name="Python 3", language="python", name="python3")), cells=cells)
(ROOT/"Refresh_Text_Embeddings_Colab.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
print(f"Built Refresh_Text_Embeddings_Colab.ipynb ({len(cells)} cells).")
