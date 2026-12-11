"""Package the active Omni pipeline and 144 videos for the Colab L4 notebook."""

import json
from pathlib import Path
import zipfile
import shutil
from feature_schema import DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file

ROOT = Path(__file__).resolve().parent


def main():
    directory = ROOT / "qwen_colab"
    directory.mkdir(exist_ok=True)
    code_files = ["generate_all_vectors.py", "omni_pipeline.py", "omni_features.py", "feature_schema.py",
                  "requirements-qwen-l4.txt", "requirements-ui.txt", "video2embeddings.py",
                  "text_embeddings.py", "make_vca_vector.py", "video_titles.json", "README.md",
                  "search_videos.py", "search_window.py", "video_similarity.py", "video_search_window.py"]
    code_files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "search_ui").glob("*")) if p.is_file()]
    videos = sorted(path for path in (ROOT / "Videos").rglob("*")
                    if path.is_file() and path.suffix.lower() in (".mp4", ".mov"))
    if len(videos) != 144:
        raise ValueError(f"Expected 144 videos; found {len(videos)}. Review the dataset before packaging.")
    from omni_pipeline import collect_videos
    collect_videos(ROOT)  # Validate titles and unique stems before creating packages.
    code_manifest = dict(pipeline_id=PIPELINE_ID, model=MODEL_ID, video_count=len(videos),
                         dimensions=DIMENSIONS, code_sha256={name: digest_file(ROOT/name) for name in code_files})
    temporary = directory / "project_code.zip.tmp"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in code_files:
            archive.write(ROOT / name, name)
        archive.writestr("code_manifest.json", json.dumps(code_manifest, indent=2))
    temporary.replace(directory / "project_code.zip")
    temporary = directory / "Videos.zip.tmp"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for video in videos:
            archive.write(video, video.relative_to(ROOT))
    temporary.replace(directory / "Videos.zip")
    manifest = dict(pipeline=MODEL_ID, pipeline_id=PIPELINE_ID, fused_dimension=DIMENSIONS["fused"],
                    video_count=len(videos), uncompressed_video_bytes=sum(path.stat().st_size for path in videos),
                    files=[dict(name=name, size_bytes=(directory/name).stat().st_size, sha256=digest_file(directory/name)) for name in ("project_code.zip", "Videos.zip")],
                    includes_environments=False, includes_model_weights=False)
    shutil.copy2(ROOT / "Run_All_Vectors_Colab.ipynb", directory / "Run_All_Vectors_Colab.ipynb")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
