"""Apply reviewed English captions and rebuild only their text/fused features.

Uses the existing pinned Omni text encoder in BF16 and local model files.
All replacement files are prepared before committing; originals are backed up.
Native video/audio embeddings are preserved byte for byte.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import torch

from feature_schema import digest_file, validate_payload
from make_vca_vector import make_vca_vector, save_fused_vector, verify_fused_metadata
from omni_pipeline import atomic_json, cached
from text_embeddings import build_video_text, encode_text

ROOT = Path(__file__).resolve().parent
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")
DIALOGUE = re.compile(r"\b(?:Human|Assistant|User)\s*:|^\s*Human\s*$", re.I | re.M)


def checked_description(segments):
    if not segments:
        raise ValueError("Replacement caption must contain timestamped segments.")
    for segment in segments:
        text = segment["description"]
        if not isinstance(text, str) or not text.strip() or CJK.search(text) or DIALOGUE.search(text):
            raise ValueError("Replacement captions must be nonempty English without dialogue continuations.")
    return "\n".join(f"[{r['start']:.2f}-{r['end']:.2f}s] {r['description'].strip()}" for r in segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repairs", type=Path, default=ROOT / "caption_repairs_20261218.json")
    args = parser.parse_args()
    specification = json.loads(args.repairs.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "pipeline_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    records = {r["stem"]: r for r in manifest["videos"]}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = ROOT / "outputs" / "caption_repairs" / stamp
    stage, backup = run / "staged", run / "backup"
    stage.mkdir(parents=True)
    backup.mkdir()
    torch.set_num_threads(4)
    planned, changes, preserved = [], [], {}
    for stem, replacements in specification["repairs"].items():
        record = records[stem]
        if digest_file(ROOT / record["relative_path"]) != record["source_sha256"]:
            raise ValueError(f"Source video changed: {stem}")
        caption_path = ROOT / "videodesc" / f"{stem}.json"
        caption = json.loads(caption_path.read_text(encoding="utf-8"))
        if len(caption["segments"]) != len(replacements):
            raise ValueError(f"Segment count mismatch for {stem}")
        segments = [dict(original, description=text) for original, text in zip(caption["segments"], replacements)]
        description = checked_description(segments)
        text_path = ROOT / "embs" / f"text_{stem}.pth"
        original_text = torch.load(text_path, map_location="cpu", weights_only=True)
        validate_payload(original_text, "text", record["source_sha256"], record["title"], config)
        if caption["description"] != original_text["description"]:
            raise ValueError(f"Caption/text metadata mismatch for {stem}")
        review = {key: value for key, value in specification.items() if key != "repairs"}
        review.update(applied_utc=datetime.now(timezone.utc).isoformat(),
                      previous_description_sha256=hashlib.sha256(caption["description"].encode()).hexdigest())
        repaired_caption = dict(caption, description=description, segments=segments, caption_repair=review)
        combined = build_video_text(record["title"], description)
        vector = encode_text(combined, model_name=original_text["model"], revision=original_text["revision"])
        repaired_text = dict(original_text, description=description, text=combined,
                             embedding=vector, caption_repair=review)
        validate_payload(repaired_text, "text", record["source_sha256"], record["title"], config)
        (stage / "videodesc").mkdir(exist_ok=True)
        (stage / "embs").mkdir(exist_ok=True)
        atomic_json(stage / "videodesc" / f"{stem}.json", repaired_caption)
        (stage / "videodesc" / f"{stem}.txt").write_text(description + "\n", encoding="utf-8")
        torch.save(repaired_text, stage / "embs" / f"text_{stem}.pth")
        for kind in ("video", "audio"):
            relative = Path("embs") / f"{kind}_{stem}.pth"
            preserved[relative.as_posix()] = digest_file(ROOT / relative)
            shutil.copy2(ROOT / relative, stage / relative)
        fused, _, _ = make_vca_vector(stem, stage / "embs", source_sha256=record["source_sha256"], title=record["title"])
        save_fused_vector(stage / "vcavectors" / f"vca_with_text_{stem}.npy", fused, stage / "embs", stem)
        verify_fused_metadata(stage / "vcavectors" / f"vca_with_text_{stem}.npy", record["source_sha256"], record["title"])
        for kind in ("captions", "text", "video", "audio"):
            if not cached(stage, record, kind, config):
                raise ValueError(f"Staged output failed provenance check: {stem}/{kind}")
        relative_paths = [Path("videodesc") / f"{stem}.txt", Path("videodesc") / f"{stem}.json",
                          Path("embs") / f"text_{stem}.pth", Path("vcavectors") / f"vca_with_text_{stem}.npy",
                          Path("vcavectors") / f"vca_with_text_{stem}.json"]
        for relative in relative_paths:
            (backup / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, backup / relative)
            planned.append(relative)
        changes.append(dict(stem=stem, old_text_embedding_sha256=digest_file(text_path),
                            new_text_embedding_sha256=digest_file(stage / "embs" / f"text_{stem}.pth"),
                            old_description=caption["description"], new_description=description))
        print(f"Prepared reviewed caption, text embedding and fused vector: {stem}", flush=True)
    committed = []
    try:
        for relative in planned:
            (stage / relative).replace(ROOT / relative)
            committed.append(relative)
        for relative, expected in preserved.items():
            if digest_file(ROOT / relative) != expected:
                raise ValueError(f"Preserved feature changed: {relative}")
        for stem in specification["repairs"]:
            for kind in ("captions", "text", "video", "audio"):
                if not cached(ROOT, records[stem], kind, config):
                    raise ValueError(f"Committed output failed validation: {stem}/{kind}")
    except Exception:
        for relative in reversed(committed):
            shutil.copy2(backup / relative, ROOT / relative)
        raise
    report = dict(applied_utc=datetime.now(timezone.utc).isoformat(), reviewed_spec=str(args.repairs),
                  changed_stems=list(specification["repairs"]), changes=changes,
                  preserved_native_feature_hashes=preserved, replaced_files=len(planned))
    atomic_json(run / "repair_report.json", report)
    print(f"Repaired {len(changes)} descriptions; replaced {len(planned)} dependent files. Backup/report: {run}", flush=True)


if __name__ == "__main__":
    main()
