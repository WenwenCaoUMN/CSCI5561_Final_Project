"""Package the active Omni pipeline and 144 videos for the Colab L4 notebook."""

import json
from pathlib import Path
import zipfile
import shutil
import hashlib
from feature_schema import DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file

ROOT = Path(__file__).resolve().parent


def main():
    directory = ROOT / "qwen_colab"
    directory.mkdir(exist_ok=True)
    code_files = ["generate_all_vectors.py", "omni_pipeline.py", "omni_features.py", "feature_schema.py",
                  "requirements-qwen-l4.txt", "requirements-ui.txt", "video2embeddings.py",
                  "text_embeddings.py", "make_vca_vector.py", "video_titles.json", "README.md",
                  "search_videos.py", "search_window.py", "video_similarity.py", "video_search_window.py",
                  "semantic_ranking.py", "caption_policy.py", "text_refresh_common.py", "refresh_text_features.py",
                  "import_text_refresh.py", "Import_Text_Refresh.cmd", "TEXT_REFRESH_COLAB.md"]
    code_files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "search_ui").glob("*")) if p.is_file()]
    videos = sorted(path for path in (ROOT / "Videos").rglob("*")
                    if path.is_file() and path.suffix.lower() in (".mp4", ".mov"))
    if len(videos) != 144:
        raise ValueError(f"Expected 144 videos; found {len(videos)}. Review the dataset before packaging.")
    from text_refresh_common import build_inputs
    from caption_policy import TEXT_REFRESH_POLICY_ID
    inputs = build_inputs(ROOT)
    code_manifest = dict(pipeline_id=PIPELINE_ID, model=MODEL_ID, video_count=len(videos),
                         dimensions=DIMENSIONS, text_refresh_policy_id=TEXT_REFRESH_POLICY_ID,
                         code_sha256={name: digest_file(ROOT/name) for name in code_files})
    temporary = directory / "project_code.zip.tmp"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in code_files:
            archive.write(ROOT / name, name)
        archive.writestr("code_manifest.json", json.dumps(code_manifest, indent=2))
    temporary.replace(directory / "project_code.zip")
    native_names = [f"embs/{kind}_{r['stem']}.pth" for r in inputs["videos"] for kind in ("video", "audio")]
    native_names += ["pipeline_config.json", "video_titles.json"]
    temporary = directory / "native_av_inputs.zip.tmp"
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in native_names:
            archive.write(ROOT/name, name)
        archive.writestr("native_av_manifest.json", json.dumps(inputs, indent=2))
    temporary.replace(directory/"native_av_inputs.zip")
    reuse_videos = False
    if (directory/"Videos.zip").is_file():
        try:
            with zipfile.ZipFile(directory/"Videos.zip") as archive:
                reuse_videos = set(archive.namelist()) == {r["relative_path"] for r in inputs["videos"]}
                if reuse_videos:
                    for record in inputs["videos"]:
                        digest = hashlib.sha256()
                        with archive.open(record["relative_path"]) as stream:
                            for block in iter(lambda: stream.read(1024*1024), b""):
                                digest.update(block)
                        if digest.hexdigest() != record["source_sha256"]:
                            reuse_videos = False
                            break
        except (OSError, zipfile.BadZipFile):
            reuse_videos = False
    if not reuse_videos:
        temporary = directory / "Videos.zip.tmp"
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for video in videos:
                archive.write(video, video.relative_to(ROOT))
        temporary.replace(directory / "Videos.zip")
    manifest = dict(pipeline=MODEL_ID, pipeline_id=PIPELINE_ID, fused_dimension=DIMENSIONS["fused"],
                    video_count=len(videos), uncompressed_video_bytes=sum(path.stat().st_size for path in videos),
                    files=[dict(name=name, size_bytes=(directory/name).stat().st_size, sha256=digest_file(directory/name)) for name in ("project_code.zip", "Videos.zip", "native_av_inputs.zip")],
                    includes_environments=False, includes_model_weights=False)
    shutil.copy2(ROOT / "Run_All_Vectors_Colab.ipynb", directory / "Run_All_Vectors_Colab.ipynb")
    shutil.copy2(ROOT / "Refresh_Text_Embeddings_Colab.ipynb", directory / "Refresh_Text_Embeddings_Colab.ipynb")
    (directory/"bundle_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
