"""Generate native Omni video/audio/text embeddings and audiovisual descriptions."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from feature_schema import (DEFAULT_SPEC, DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file,
                            fingerprint, signature, unit_vector, validate_payload)

ROOT = Path(__file__).resolve().parent
MODELS = {kind: MODEL_ID for kind in ("video", "audio", "captions", "text")}
STAGES = ("media", "encode", "fuse", "validate")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def collect_videos(project, scope="all", limit=None):
    from text_embeddings import get_video_title
    records, stems = [], set()
    for path in sorted((project / "Videos").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".mp4", ".mov"):
            continue
        relative = path.relative_to(project)
        degraded = "degraded" in relative.parts
        if scope == "originals" and degraded:
            continue
        if path.stem in stems:
            raise ValueError(f"Duplicate video stem: {path.stem}")
        stems.add(path.stem)
        records.append(dict(stem=path.stem, relative_path=relative.as_posix(),
                            title=get_video_title(path, project / "video_titles.json"),
                            source_sha256=digest_file(path), size_bytes=path.stat().st_size,
                            group=path.parent.parent.name if degraded else "original"))
        if limit is not None and len(records) >= limit:
            break
    if not records:
        raise ValueError("No MP4/MOV input videos found.")
    return records


def media_directory(project, record, spec):
    settings = {key: spec[key] for key in ("chunk_seconds", "frames_per_chunk", "frame_size", "audio_sampling_rate")}
    return project / ".search_cache" / "omni_media" / record["source_sha256"] / fingerprint(settings)[:16]


def read_segment(path, spec):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        frames, audio = data["frames"], data["audio"]
    if frames.shape != (spec["frames_per_chunk"], spec["frame_size"], spec["frame_size"], 3) or frames.dtype != np.uint8:
        raise ValueError(f"Invalid cached frames: {path}")
    if audio.ndim != 1 or len(audio) < 800 or not np.isfinite(audio).all():
        raise ValueError(f"Missing or invalid segment audio: {path}")
    return frames, audio


def decode_media(project, record, spec=None):
    import imageio_ffmpeg
    import numpy as np
    import re
    spec = spec or DEFAULT_SPEC
    directory = media_directory(project, record, spec)
    metadata_path = directory / "media.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata["source_sha256"] != record["source_sha256"] or not metadata["segments"]:
                raise ValueError("Stale media metadata")
            for segment in metadata["segments"]:
                read_segment(directory / segment["file"], spec)
            return metadata
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
            pass
    directory.mkdir(parents=True, exist_ok=True)
    video = project / record["relative_path"]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    flags = dict(capture_output=True, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    probe = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-i", str(video)], **flags)
    match = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", probe.stderr.decode("utf-8", errors="replace"))
    if not match:
        raise ValueError("Unable to read video duration.")
    duration = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration.")
    # Balanced contiguous windows avoid sub-50-ms final segments.
    count = max(1, math.ceil(duration / spec["chunk_seconds"]))
    segments = []
    side, frames_count = spec["frame_size"], spec["frames_per_chunk"]
    for index in range(count):
        start, end = duration * index / count, duration * (index + 1) / count
        length = end - start
        base = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2",
                "-ss", f"{start:.9f}", "-i", str(video), "-t", f"{length:.9f}"]
        filters = (f"fps={frames_count/length:.12f},scale={side}:{side}:force_original_aspect_ratio=decrease,"
                   f"pad={side}:{side}:(ow-iw)/2:(oh-ih)/2")
        raw = subprocess.run(base + ["-map", "0:v:0", "-an", "-vf", filters, "-filter_threads", "1",
                                    "-frames:v", str(frames_count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], **flags)
        if raw.returncode or len(raw.stdout) < side * side * 3:
            raise ValueError("Cannot decode video segment: " + raw.stderr.decode(errors="replace")[-1000:])
        frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, side, side, 3).copy()
        if len(frames) < frames_count:
            frames = np.concatenate([frames, np.repeat(frames[-1:], frames_count-len(frames), axis=0)])
        raw = subprocess.run(base + ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(spec["audio_sampling_rate"]),
                                    "-f", "f32le", "pipe:1"], **flags)
        if raw.returncode or not raw.stdout:
            raise ValueError("Cannot decode primary audio track: " + raw.stderr.decode(errors="replace")[-1000:])
        audio = np.frombuffer(raw.stdout, dtype="<f4").copy()
        if len(audio) < 800 or not np.isfinite(audio).all():
            raise ValueError("Audio segment is missing, too short, or invalid.")
        path = directory / f"segment_{index:04d}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, frames=frames[:frames_count], audio=np.clip(audio, -1, 1))
        path.with_suffix(".tmp").replace(path)
        segments.append(dict(file=path.name, start=start, end=end, duration=length, audio_samples=len(audio)))
    metadata = dict(duration_seconds=duration, source_sha256=record["source_sha256"], segments=segments)
    atomic_json(metadata_path, metadata)
    return metadata


def output_path(output, record, kind):
    if kind == "captions":
        return output / "videodesc" / f"{record['stem']}.json"
    return output / "embs" / f"{kind}_{record['stem']}.pth"


def cached(output, record, kind, config):
    import torch
    path = output_path(output, record, kind)
    try:
        payload = (json.loads(path.read_text(encoding="utf-8")) if kind == "captions"
                   else torch.load(path, map_location="cpu", weights_only=True))
        validate_payload(payload, kind, record["source_sha256"], record["title"], config)
        if kind in ("captions", "text"):
            description = (output / "videodesc" / f"{record['stem']}.txt").read_text(encoding="utf-8").strip()
            if description != payload["description"]:
                return False
        return True
    except Exception:
        return False


def provenance(record, config):
    return dict(pipeline_id=PIPELINE_ID, model=MODEL_ID, revision=config["revision"],
                feature_signature=signature(config), source=record["relative_path"],
                source_sha256=record["source_sha256"], filename=Path(record["relative_path"]).name,
                video_path=record["relative_path"])


def save_feature(output, record, kind, vector, config, **metadata):
    import torch
    path = output_path(output, record, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(provenance(record, config), embedding=unit_vector(vector, DIMENSIONS[kind]), **metadata)
    validate_payload(payload, kind, record["source_sha256"], record["title"], config)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def encode_records(records, project, output, config, device, text_only=False):
    import torch
    from omni_features import OmniEncoder
    kinds = ("text",) if text_only else tuple(MODELS)
    pending = [record for record in records if not all(cached(output, record, kind, config) for kind in kinds)]
    if not pending:
        print(f"All {len(records)} Omni outputs are current.", flush=True)
        return
    encoder = OmniEncoder(config["revision"], device, config["spec"]["attention"])
    if config["revision"] and encoder.revision != config["revision"]:
        raise ValueError("Loaded model revision differs from pinned pipeline revision.")
    config["revision"] = encoder.revision
    atomic_json(output / "pipeline_config.json", config)
    for index, record in enumerate(pending, 1):
        started = time.monotonic()
        needed = {kind for kind in kinds if not cached(output, record, kind, config)}
        if text_only and not cached(output, record, "captions", config):
            raise ValueError(f"Generate validated Omni audiovisual descriptions first: {record['stem']}")
        if needed & {"video", "audio", "captions"}:
            metadata = decode_media(project, record, config["spec"])
            directory = media_directory(project, record, config["spec"])
            sums, weights, captions = {}, {}, []
            for segment in metadata["segments"]:
                frames, audio = read_segment(directory / segment["file"], config["spec"])
                result = encoder.encode_segment(frames, audio, segment["duration"], config["spec"],
                                                "video" in needed, "audio" in needed, "captions" in needed)
                for kind in ("video", "audio"):
                    if kind in result:
                        weight = segment["duration"] if kind == "video" else len(audio)
                        sums[kind] = sums.get(kind, 0) + result[kind] * weight
                        weights[kind] = weights.get(kind, 0) + weight
                if "description" in result:
                    caption = dict(start=segment["start"], end=segment["end"], description=result["description"])
                    if "caption_generation" in result:
                        caption["generation"] = result["caption_generation"]
                    captions.append(caption)
            for kind in sums:
                save_feature(output, record, kind, sums[kind] / weights[kind], config, segments=len(metadata["segments"]))
            if "captions" in needed:
                description = "\n".join(f"[{row['start']:.2f}-{row['end']:.2f}s] {row['description']}" for row in captions)
                path = output / "videodesc" / f"{record['stem']}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(description + "\n", encoding="utf-8")
                atomic_json(output_path(output, record, "captions"), dict(provenance(record, config), description=description, segments=captions))
        if "text" in kinds and not cached(output, record, "text", config):
            from text_embeddings import build_video_text
            description = (output / "videodesc" / f"{record['stem']}.txt").read_text(encoding="utf-8").strip()
            text = build_video_text(record["title"], description)
            save_feature(output, record, "text", encoder.encode_text(text), config,
                         title=record["title"], description=description, text=text)
        print(f"[Omni {index}/{len(pending)}] {record['stem']} ({time.monotonic()-started:.1f}s)", flush=True)
    del encoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def fuse_record(output, record):
    from make_vca_vector import make_vca_vector, save_fused_vector
    vector, _, _ = make_vca_vector(record["stem"], output / "embs",
                                  source_sha256=record["source_sha256"], title=record["title"])
    save_fused_vector(output / "vcavectors" / f"vca_with_text_{record['stem']}.npy", vector,
                      output / "embs", record["stem"])
    return vector


def validate_all(output, records, config):
    import numpy as np
    from make_vca_vector import make_vca_vector, verify_fused_metadata
    results = []
    for record in records:
        errors = [f"Missing, stale, or invalid {kind} output" for kind in MODELS if not cached(output, record, kind, config)]
        try:
            expected, _, _ = make_vca_vector(record["stem"], output / "embs", source_sha256=record["source_sha256"], title=record["title"])
            path = output / "vcavectors" / f"vca_with_text_{record['stem']}.npy"
            fused = np.load(path, allow_pickle=False)
            verify_fused_metadata(path, record["source_sha256"], record["title"], signature(config))
            if fused.shape != (DIMENSIONS["fused"],) or not np.isfinite(fused).all() or not np.allclose(fused, expected, atol=1e-6):
                errors.append("Invalid composite vector or mismatched component order")
        except Exception as exc:
            errors.append(str(exc))
        results.append(dict(stem=record["stem"], source=record["relative_path"], passed=not errors, errors=errors))
    report = dict(pipeline_id=PIPELINE_ID, expected=len(records), passed=sum(row["passed"] for row in results),
                  failed=sum(not row["passed"] for row in results), dimensions=DIMENSIONS,
                  retrieval_tested=False, results=results)
    atomic_json(output / "validation_report.json", report)
    print(f"VALIDATION: {report['passed']}/{len(records)} complete; {report['failed']} failed.", flush=True)
    if report["failed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--scope", choices=("all", "originals"), default="all")
    parser.add_argument("--stage", choices=("all", "text") + STAGES, default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--video-path", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--min-vram-gb", type=float, default=20)
    parser.add_argument("--chunk-seconds", type=float)
    parser.add_argument("--frames-per-chunk", type=int)
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2"))
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("threads, workers, and limit must be positive.")
    project, output = args.project_dir.resolve(), args.output_dir.resolve()
    os.environ.setdefault("HF_HOME", str(project / ".model_cache" / "huggingface"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.video_path:
        video = args.video_path.resolve()
        if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov") or not args.title or not args.title.strip():
            parser.error("--video-path needs an existing MP4/MOV and a nonempty --title.")
        try:
            relative = video.relative_to(project).as_posix()
        except ValueError:
            relative = str(video)
        records = [dict(stem=video.stem, relative_path=relative, title=args.title.strip(),
                        source_sha256=digest_file(video), size_bytes=video.stat().st_size, group="query")]
    else:
        if args.title:
            parser.error("--title requires --video-path.")
        records = collect_videos(project, args.scope, args.limit)
    config_path = output / "pipeline_config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("pipeline_id") != PIPELINE_ID or config.get("dimensions") != DIMENSIONS:
            raise ValueError("Different feature space in output directory. Use a new directory for Omni outputs.")
    else:
        config = dict(pipeline_id=PIPELINE_ID, model=MODEL_ID, revision=None, dimensions=DIMENSIONS, spec=dict(DEFAULT_SPEC))
    for key, value in (("chunk_seconds", args.chunk_seconds), ("frames_per_chunk", args.frames_per_chunk), ("attention", args.attention)):
        if value is not None:
            if config["revision"] and config["spec"][key] != value:
                raise ValueError("Extraction settings differ from pinned outputs. Use a new output directory.")
            config["spec"][key] = value
    spec = config["spec"]
    if not math.isfinite(spec["chunk_seconds"]) or not 0.5 <= spec["chunk_seconds"] <= 15:
        parser.error("--chunk-seconds must be between 0.5 and 15 for the L4 profile.")
    if spec["frames_per_chunk"] < 2 or spec["frames_per_chunk"] % 2 or spec["frames_per_chunk"] > 16:
        parser.error("--frames-per-chunk must be an even number from 2 to 16.")
    output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "media", "encode"):
        atomic_json(output / "input_manifest.json", dict(count=len(records), videos=records))
    atomic_json(config_path, config)
    if args.stage == "all":
        for stage in STAGES:
            command = [sys.executable, str(Path(__file__).resolve()), "--project-dir", str(project), "--output-dir", str(output),
                       "--scope", args.scope, "--device", args.device, "--threads", str(args.threads), "--workers", str(args.workers),
                       "--stage", stage, "--min-vram-gb", str(args.min_vram_gb)]
            if args.limit:
                command += ["--limit", str(args.limit)]
            if args.video_path:
                command += ["--video-path", str(args.video_path.resolve()), "--title", args.title]
            print(f"\n=== {stage.upper()} ===", flush=True)
            subprocess.run(command, check=True)
        return
    if args.stage == "media":
        outcomes = []
        grouped = {}
        for record in records:
            grouped.setdefault(record["source_sha256"], []).append(record)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(decode_media, project, group[0], spec): group for group in grouped.values()}
            for future in as_completed(futures):
                try:
                    result = dict(passed=True, **future.result())
                except Exception as exc:
                    result = dict(passed=False, error=str(exc))
                for record in futures[future]:
                    outcomes.append(dict(stem=record["stem"], **result))
                    print(f"[media {len(outcomes)}/{len(records)}] {record['stem']}: {'OK' if result['passed'] else result['error']}", flush=True)
                atomic_json(output / "media_report.json", dict(expected=len(records), passed=sum(row["passed"] for row in outcomes), results=outcomes))
        if not all(row["passed"] for row in outcomes):
            raise SystemExit(1)
        return
    if args.stage == "validate":
        validate_all(output, records, config)
        return
    if args.stage == "fuse":
        for record in records:
            if not all(cached(output, record, kind, config) for kind in MODELS):
                raise ValueError(f"Cannot fuse stale/incomplete outputs: {record['stem']}")
            fuse_record(output, record)
        return
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        raise RuntimeError("No CUDA GPU. Use Colab L4 or explicitly request --device cpu for slow diagnostics.")
    precision = "bfloat16" if device == "cuda" else "float32"
    if config["revision"] and spec["precision"] != precision:
        raise ValueError("CPU/GPU precision differs from pinned feature definition; use a new output directory.")
    spec["precision"] = precision
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA GPU is required; select an L4 runtime.")
        if torch.cuda.get_device_properties(0).total_memory / 1024**3 < args.min_vram_gb:
            raise RuntimeError(f"This profile requires at least {args.min_vram_gb} GiB VRAM.")
        torch.cuda.reset_peak_memory_stats()
    try:
        encode_records(records, project, output, config, device, text_only=args.stage == "text")
    finally:
        if device == "cuda":
            atomic_json(output / "runtime_report.json", dict(device=torch.cuda.get_device_name(0),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                        peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3))


if __name__ == "__main__":
    main()
