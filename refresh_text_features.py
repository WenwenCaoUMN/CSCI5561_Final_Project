"""Colab/local refresh: constrained Qwen descriptions -> title+description text -> fusion."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from caption_policy import TEXT_REFRESH_POLICY_ID, single_paragraph, validate_paragraph
from feature_schema import digest_file, fingerprint
from omni_pipeline import atomic_json, decode_media, media_directory, provenance, read_segment, save_feature, fuse_record
from text_embeddings import build_video_text
from text_refresh_common import (build_inputs, copy_native_inputs, export_results, make_run_manifest,
                                  record_paths, validate_dataset, validate_record)

ROOT = Path(__file__).resolve().parent


def prepare_run(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if project == output:
        raise ValueError("Use a separate refresh output directory; native project inputs remain intact.")
    inputs = build_inputs(project)
    run = make_run_manifest(inputs)
    run_path = output/"text_refresh_run.json"
    output.mkdir(parents=True, exist_ok=True)
    if run_path.is_file():
        saved = json.loads(run_path.read_text(encoding="utf-8"))
        if saved != run:
            raise ValueError("Inputs, titles, checkpoint or caption policy changed. Select a new output directory.")
    else:
        if list((output/"embs").glob("text_*.pth")) or list((output/"videodesc").glob("*.json")):
            raise ValueError("Output contains unversioned old descriptions/features. Select a fresh output directory.")
        atomic_json(run_path, run)
    atomic_json(output/"pipeline_config.json", inputs["config"])
    atomic_json(output/"input_manifest.json", dict(count=inputs["count"], videos=inputs["videos"]))
    copy_native_inputs(project, output, inputs["videos"])
    return run


def refresh(project, output, run, limit=None, device="cuda", encoder_factory=None):
    import torch
    from omni_features import OmniEncoder
    records = run["inputs"]["videos"][:limit] if limit else run["inputs"]["videos"]
    config = run["inputs"]["config"]
    pending = []
    for record in records:
        try:
            validate_record(output, record, run)
            print(f"[resume] {record['stem']}", flush=True)
        except Exception:
            pending.append(record)
    if not pending:
        return validate_dataset(output, run, records)
    constructor = encoder_factory or OmniEncoder
    encoder = constructor(config["revision"], device, config["spec"]["attention"], precision="bfloat16")
    if encoder.revision != config["revision"]:
        raise ValueError("Loaded model revision differs from the pinned native inputs.")
    for index, record in enumerate(pending, 1):
        stem, started = record["stem"], time.monotonic()
        status_path = output/".record_status"/f"{stem}.json"
        atomic_json(status_path, dict(state="running", run_signature=run["run_signature"]))
        try:
            metadata = decode_media(project, record, config["spec"])
            directory = media_directory(project, record, config["spec"])
            segments = []
            for number, segment in enumerate(metadata["segments"], 1):
                frames, audio = read_segment(directory/segment["file"], config["spec"])
                print(f"[{index}/{len(pending)}] {stem}: segment {number}/{len(metadata['segments'])}", flush=True)
                result = encoder.encode_segment(frames, audio, segment["duration"], config["spec"],
                                                want_video=False, want_audio=False, want_caption=True)
                segments.append(dict(start=segment["start"], end=segment["end"],
                    description=single_paragraph(result["description"]), generation=result["caption_generation"]))
            description, summary = encoder.summarize_captions([r["description"] for r in segments])
            validate_paragraph(description)
            refresh_meta = dict(policy_id=TEXT_REFRESH_POLICY_ID, run_signature=run["run_signature"],
                model=config["model"], revision=config["revision"], assistant_authored_caption=False,
                video_input=True, audio_input=True, description_sha256=hashlib.sha256(description.encode()).hexdigest(),
                generated_utc=datetime.now(timezone.utc).isoformat(), device=device, precision="bfloat16")
            caption = dict(provenance(record, config), description=description, segments=segments,
                           caption_summary=summary, text_refresh=refresh_meta)
            (output/"videodesc").mkdir(exist_ok=True)
            (output/"videodesc"/f"{stem}.txt").write_text(description+"\n", encoding="utf-8")
            atomic_json(output/"videodesc"/f"{stem}.json", caption)
            # Only this cleaned final paragraph is encoded, with the existing title.
            text = build_video_text(record["title"], description)
            save_feature(output, record, "text", encoder.encode_text(text), config,
                         title=record["title"], description=description, text=text, text_refresh=refresh_meta)
            fuse_record(output, record)
            validate_record(output, record, run, require_status=False)
            atomic_json(status_path, dict(state="complete", run_signature=run["run_signature"],
                elapsed_seconds=round(time.monotonic()-started, 2),
                files={name:digest_file(output/name) for name in record_paths(stem)}))
            print(f"[saved] {stem}: {description}", flush=True)
            atomic_json(output/"runtime_report.json", dict(device=device, precision="bfloat16",
                model=config["model"], revision=config["revision"], policy_id=TEXT_REFRESH_POLICY_ID,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3 if device=="cuda" else None,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3 if device=="cuda" else None))
        except Exception as exc:
            atomic_json(status_path, dict(state="failed", run_signature=run["run_signature"], error=str(exc)))
            raise
    del encoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return validate_dataset(output, run, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["inputs", "generate", "validate", "export"], default="generate")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--zip-path", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    project, output = args.project_dir.resolve(), args.output_dir.resolve()
    os.environ.setdefault("HF_HOME", str(project/".model_cache"/"huggingface"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run = prepare_run(project, output)
    if args.stage == "inputs":
        print(f"Verified {run['inputs']['count']} videos, fixed titles, checkpoint and native audio/video features.")
        return
    if args.stage == "export":
        if not args.zip_path or args.limit:
            parser.error("Export needs --zip-path and the complete dataset without --limit.")
        export_results(output, args.zip_path)
        print(f"Downloadable incremental results: {args.zip_path}")
        return
    if args.stage == "generate":
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(0)
        if args.device == "cuda":
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("Select a BF16-capable Colab GPU; L4 is recommended.")
            if torch.cuda.get_device_properties(0).total_memory/1024**3 < 20:
                raise RuntimeError("This profile requires at least 20 GiB VRAM. Select an L4-class runtime.")
            torch.cuda.reset_peak_memory_stats()
        report = refresh(project, output, run, args.limit, args.device)
    else:
        records = run["inputs"]["videos"][:args.limit] if args.limit else None
        report = validate_dataset(output, run, records)
    atomic_json(output/"validation_report.json", report)
    print(f"VALIDATION: {report['passed']}/{report['expected']} complete; {report['failed']} failed.")
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
