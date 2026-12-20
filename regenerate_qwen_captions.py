"""Regenerate selected captions with pinned Qwen audiovisual inference, then text/fusion.

No assistant-authored captions are used as input or fallback. Existing native
video/audio feature bytes are preserved. Raw model outputs and token IDs are audited.
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".model_cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
from datetime import datetime, timezone
import gc
import json
import shutil
import time

import torch

from feature_schema import digest_file, validate_payload
from make_vca_vector import make_vca_vector, save_fused_vector
from omni_features import CAPTION_POLICY_ID, OmniEncoder
from omni_pipeline import atomic_json, cached, decode_media, media_directory, read_segment
from repair_text_captions import checked_description
from text_embeddings import build_video_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", default=["crumpling_paper_add_bgm_vis_d", "crumpling_paper_add_bgm_vis_aud_d"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = json.loads((ROOT / "pipeline_config.json").read_text(encoding="utf-8"))
    if args.precision != config["spec"]["precision"]:
        raise ValueError("Text feature precision must match the existing pinned index.")
    records = {r["stem"]: r for r in json.loads((ROOT / "input_manifest.json").read_text(encoding="utf-8"))["videos"]}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = ROOT / "outputs" / "qwen_caption_regeneration" / stamp
    stage, backup = run / "staged", run / "backup"
    (stage / "embs").mkdir(parents=True)
    (stage / "videodesc").mkdir()
    backup.mkdir()
    preserved, planned, outputs = {}, [], []
    print(f"Loading pinned Qwen audiovisual Thinker on {args.device}, {args.precision}; revision={config['revision']}", flush=True)
    started = time.monotonic()
    encoder = OmniEncoder(config["revision"], args.device, config["spec"]["attention"], precision=args.precision)
    if encoder.revision != config["revision"]:
        raise ValueError("Loaded a different checkpoint revision.")
    print(f"Thinker loaded in {time.monotonic()-started:.1f}s; processor={type(encoder.processor).__name__}", flush=True)
    for stem in args.stems:
        record = records[stem]
        if digest_file(ROOT / record["relative_path"]) != record["source_sha256"]:
            raise ValueError(f"Source changed: {stem}")
        old_caption = json.loads((ROOT / "videodesc" / f"{stem}.json").read_text(encoding="utf-8"))
        metadata = decode_media(ROOT, record, config["spec"])
        directory = media_directory(ROOT, record, config["spec"])
        captions = []
        for number, segment in enumerate(metadata["segments"], 1):
            frames, audio = read_segment(directory / segment["file"], config["spec"])
            tick = time.monotonic()
            print(f"Generating {stem}, segment {number}/{len(metadata['segments'])}, {segment['start']:.2f}-{segment['end']:.2f}s", flush=True)
            # Title and former descriptions are deliberately not part of the input.
            result = encoder.encode_segment(frames, audio, segment["duration"], config["spec"],
                                            want_video=False, want_audio=False, want_caption=True)
            captions.append(dict(start=segment["start"], end=segment["end"],
                description=result["description"], generation=result["caption_generation"]))
            atomic_json(run / f"{stem}_raw_generations.json", captions)
            print(f"Qwen caption ({time.monotonic()-tick:.1f}s): {result['description']}", flush=True)
        description = checked_description(captions)
        audit = dict(method="qwen25_omni_audiovisual_regeneration", model=old_caption["model"],
                     revision=encoder.revision, policy_id=CAPTION_POLICY_ID, device=args.device,
                     precision=args.precision, generated_utc=datetime.now(timezone.utc).isoformat(),
                     video_input=True, audio_input=True, assistant_authored_caption=False,
                     source_sha256=record["source_sha256"],
                     previous_caption_file_sha256=digest_file(ROOT / "videodesc" / f"{stem}.json"))
        caption_payload = dict(old_caption, description=description, segments=captions, caption_regeneration=audit)
        caption_payload.pop("caption_repair", None)
        atomic_json(stage / "videodesc" / f"{stem}.json", caption_payload)
        (stage / "videodesc" / f"{stem}.txt").write_text(description + "\n", encoding="utf-8")
        old_text = torch.load(ROOT / "embs" / f"text_{stem}.pth", map_location="cpu", weights_only=True)
        combined = build_video_text(record["title"], description)
        text_payload = dict(old_text, description=description, text=combined,
                            embedding=encoder.encode_text(combined), caption_regeneration=audit)
        text_payload.pop("caption_repair", None)
        validate_payload(text_payload, "text", record["source_sha256"], record["title"], config)
        torch.save(text_payload, stage / "embs" / f"text_{stem}.pth")
        for kind in ("video", "audio"):
            relative = Path("embs") / f"{kind}_{stem}.pth"
            preserved[relative.as_posix()] = digest_file(ROOT / relative)
            shutil.copy2(ROOT / relative, stage / relative)
        vector, _, _ = make_vca_vector(stem, stage / "embs", source_sha256=record["source_sha256"], title=record["title"])
        save_fused_vector(stage / "vcavectors" / f"vca_with_text_{stem}.npy", vector, stage / "embs", stem)
        for kind in ("captions", "text", "video", "audio"):
            if not cached(stage, record, kind, config):
                raise ValueError(f"Staged data failed consistency check: {stem}/{kind}")
        for relative in [Path("videodesc") / f"{stem}.txt", Path("videodesc") / f"{stem}.json",
                         Path("embs") / f"text_{stem}.pth", Path("vcavectors") / f"vca_with_text_{stem}.npy",
                         Path("vcavectors") / f"vca_with_text_{stem}.json"]:
            (backup / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, backup / relative)
            planned.append(relative)
        outputs.append(dict(stem=stem, description=description, caption_regeneration=audit))
    del encoder
    gc.collect()
    report = dict(applied=False, run_directory=str(run), policy_id=CAPTION_POLICY_ID,
                  preserved_native_feature_hashes=preserved, results=outputs)
    atomic_json(run / "regeneration_report.json", report)
    if args.apply:
        committed = []
        try:
            for relative in planned:
                (stage / relative).replace(ROOT / relative)
                committed.append(relative)
            for relative, expected in preserved.items():
                if digest_file(ROOT / relative) != expected:
                    raise ValueError(f"Native feature unexpectedly changed: {relative}")
            for stem in args.stems:
                for kind in ("captions", "text", "video", "audio"):
                    if not cached(ROOT, records[stem], kind, config):
                        raise ValueError(f"Committed data failed consistency check: {stem}/{kind}")
        except Exception:
            for relative in reversed(committed):
                shutil.copy2(backup / relative, ROOT / relative)
            raise
        report["applied"] = True
        atomic_json(run / "regeneration_report.json", report)
    print(f"Completed Qwen-authored regeneration; applied={args.apply}; audit={run}", flush=True)


if __name__ == "__main__":
    main()
