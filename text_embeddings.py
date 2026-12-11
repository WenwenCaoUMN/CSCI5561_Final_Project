"""Encode text with the same Omni decoder and pooling used by the video index."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from feature_schema import MODEL_ID

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TEXT_MODEL = MODEL_ID


def build_video_text(title, description):
    if not isinstance(title, str) or not title.strip():
        raise ValueError("An English video title is required.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("A nonempty Omni audiovisual description is required.")
    return f"Title: {title.strip()}\nDescription: {description.strip()}"


def load_titles(titles_path):
    titles = json.loads(Path(titles_path).read_text(encoding="utf-8"))
    if not isinstance(titles, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v.strip() for k, v in titles.items()):
        raise ValueError("Titles must map video stems to nonempty English titles.")
    return titles


def get_video_title(video_path, titles_path, title=None):
    if title is not None:
        if not title.strip():
            raise ValueError("--title must not be empty.")
        return title.strip()
    stem = Path(video_path).stem
    base = re.sub(r"_(vis_aud_d|vis_d|aud_d)$", "", stem)
    titles = load_titles(titles_path)
    result = titles.get(stem, titles.get(base))
    if not result:
        raise ValueError(f"Add an English title for '{stem}' to {titles_path}, or pass --title.")
    return result.strip()


@lru_cache(maxsize=1)
def _load_text_model(model_name, device, revision=None):
    if model_name != MODEL_ID:
        raise ValueError("Text queries must use Qwen2.5-Omni-3B to match the index.")
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".model_cache" / "huggingface"))
    from omni_features import OmniTextEncoder
    return OmniTextEncoder(revision=revision, device=device)


def encode_text(text, model_name=DEFAULT_TEXT_MODEL, device="cpu", revision=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot embed empty text.")
    return _load_text_model(model_name, device, revision).encode_text(text.strip())


def main():
    parser = argparse.ArgumentParser(description="Refresh Omni text embeddings using validated audiovisual captions.")
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--videoname")
    select.add_argument("--all", action="store_true")
    parser.add_argument("--output-root", type=Path, default=PROJECT_DIR)
    parser.add_argument("--title")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    command = [sys.executable, str(PROJECT_DIR / "generate_all_vectors.py"), "--stage", "text",
               "--output-dir", str(args.output_root.resolve()), "--device", args.device]
    if args.videoname:
        from video2embeddings import resolve_video_path
        path = resolve_video_path(args.videoname)
        command += ["--video-path", str(path), "--title", get_video_title(path, PROJECT_DIR / "video_titles.json", args.title)]
    elif args.title:
        parser.error("--title requires --videoname.")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
