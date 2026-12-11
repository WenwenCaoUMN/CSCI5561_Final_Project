"""Generate native Qwen2.5-Omni-3B audio/video/text features for one video."""

import argparse
from pathlib import Path
import subprocess
import sys

from text_embeddings import get_video_title

PROJECT_DIR = Path(__file__).resolve().parent
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--videoname", help="MP4/MOV filename, stem, or relative path inside Videos/.")
    selection.add_argument("--video-path", type=Path, help="Explicit local MP4/MOV path, including an uploaded query video.")
    parser.add_argument("--output-root", type=Path, default=PROJECT_DIR, help="Root for embs/, videodesc/, and vectors.")
    parser.add_argument("--titles-file", type=Path, default=PROJECT_DIR / "video_titles.json")
    parser.add_argument("--title", help="Override this video's English title.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--min-vram-gb", type=float, default=20)
    return parser.parse_args()


def resolve_video_path(videoname, project_dir=PROJECT_DIR):
    filename = Path(videoname)
    if filename.anchor or ".." in filename.parts or videoname in ("", ".", ".."):
        raise ValueError("--videoname must be a filename or relative path inside Videos/.")
    extension = filename.suffix.lower()
    if extension and extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("Only MP4 and MOV videos are supported; use a .mp4 or .mov filename.")
    extensions = {extension} if extension else SUPPORTED_VIDEO_EXTENSIONS
    videos_dir = project_dir / "Videos"
    if len(filename.parts) > 1:
        search_dir = videos_dir / filename.parent
        candidates = search_dir.iterdir() if search_dir.is_dir() else ()
    else:
        candidates = videos_dir.rglob("*")
    matches = sorted(
        path for path in candidates
        if path.is_file() and path.suffix.lower() in extensions and path.stem == filename.stem
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        choices = ", ".join(str(path.relative_to(videos_dir)) for path in matches)
        raise ValueError(
            f"Multiple video files match {filename.name}. Specify a relative path "
            f"including its extension inside Videos/: {choices}"
        )
    raise FileNotFoundError(f"Video not found in {videos_dir}: {filename}")


def main():
    args = parse_args()
    try:
        if args.video_path is not None:
            video_path = args.video_path.resolve()
            if not video_path.is_file() or video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                raise ValueError("--video-path must be an existing MP4 or MOV file.")
        else:
            video_path = resolve_video_path(args.videoname)
        title = get_video_title(video_path, args.titles_file, args.title)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    command = [
        sys.executable, str(PROJECT_DIR / "generate_all_vectors.py"),
        "--project-dir", str(PROJECT_DIR),
        "--output-dir", str(args.output_root.resolve()),
        "--video-path", str(video_path),
        "--title", title,
        "--device", args.device,
        "--min-vram-gb", str(args.min_vram_gb),
    ]
    subprocess.run(command, cwd=PROJECT_DIR, check=True)


if __name__ == "__main__":
    main()
