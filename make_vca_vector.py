"""Fuse validated 2048-D native Omni video, audio, and text blocks."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from feature_schema import DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file, unit_vector, validate_components


def load_components(video_id, embs_dir, include_text=True, source_sha256=None, title=None):
    kinds = ("video", "audio", "text") if include_text else ("video", "audio")
    payloads = {kind: torch.load(Path(embs_dir) / f"{kind}_{video_id}.pth", map_location="cpu", weights_only=True) for kind in kinds}
    validate_components(payloads, source_sha256, title)
    return payloads


def make_vca_vector(video_id, embs_dir, flatten=True, include_text=True, text_weight=1.0,
                    source_sha256=None, title=None):
    if include_text and not flatten:
        raise ValueError("Text features require a flat vector; --keep-2d requires --without-text.")
    if not math.isfinite(text_weight) or text_weight < 0:
        raise ValueError("Text weight must be finite and non-negative.")
    payloads = load_components(video_id, embs_dir, include_text, source_sha256, title)
    parts = [unit_vector(payloads[kind]["embedding"], DIMENSIONS[kind]) for kind in payloads]
    if include_text:
        parts[-1] = parts[-1] * text_weight
    vector = torch.cat(parts).numpy()
    if not flatten:
        vector = vector.reshape(2, DIMENSIONS["video"])
    return vector, payloads["video"]["embedding"], payloads["audio"]["embedding"]


def save_fused_vector(path, vector, embs_dir, video_id, include_text=True, text_weight=1.0):
    from omni_pipeline import atomic_json
    path = Path(path)
    payloads = load_components(video_id, embs_dir, include_text)
    first = payloads["video"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.suffix == ".npy":
        with temporary.open("wb") as stream:
            np.save(stream, vector)
    else:
        torch.save(torch.from_numpy(vector), temporary)
    temporary.replace(path)
    atomic_json(path.with_suffix(".json"), dict(
        pipeline_id=PIPELINE_ID, model=MODEL_ID, revision=first["revision"],
        feature_signature=first["feature_signature"], source_sha256=first["source_sha256"],
        title=payloads.get("text", {}).get("title"), vector_sha256=digest_file(path),
        dimensions=int(vector.size), block_order=list(payloads), text_weight=text_weight,
        components={kind: digest_file(Path(embs_dir) / f"{kind}_{video_id}.pth") for kind in payloads},
    ))


def verify_fused_metadata(path, source_sha256=None, title=None, feature_signature=None):
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (metadata.get("pipeline_id") != PIPELINE_ID or metadata.get("model") != MODEL_ID
            or metadata.get("dimensions") != DIMENSIONS["fused"]
            or metadata.get("block_order") != ["video", "audio", "text"]
            or metadata.get("text_weight") != 1.0 or not metadata.get("revision")
            or not metadata.get("feature_signature") or not metadata.get("source_sha256")
            or metadata.get("vector_sha256") != digest_file(path)):
        raise ValueError("Invalid composite provenance or nondefault fusion weights; rebuild the index.")
    for key, expected in (("source_sha256", source_sha256), ("title", title), ("feature_signature", feature_signature)):
        if expected is not None and metadata.get(key) != expected:
            raise ValueError(f"Stale composite {key}; regenerate this video.")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videoname", required=True)
    parser.add_argument("--embs-dir", type=Path, default=Path("embs"))
    parser.add_argument("--output-dir", type=Path, default=Path("vcavectors"))
    parser.add_argument("--output-format", choices=("npy", "pth"), default="npy")
    parser.add_argument("--without-text", action="store_true")
    parser.add_argument("--keep-2d", action="store_true")
    parser.add_argument("--text-weight", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.keep_2d and not args.without_text:
        parser.error("--keep-2d requires --without-text.")
    if Path(args.videoname).name != args.videoname or args.videoname in (".", ".."):
        parser.error("Use a video stem, not a path.")
    prefix = "vca_" if args.without_text else "vca_with_text_"
    path = args.output_dir / f"{prefix}{args.videoname}.{args.output_format}"
    if path.exists() and not args.overwrite:
        print(f"Output exists; use --overwrite: {path}")
        return
    vector, _, _ = make_vca_vector(args.videoname, args.embs_dir, flatten=not args.keep_2d,
                                   include_text=not args.without_text, text_weight=args.text_weight)
    save_fused_vector(path, vector, args.embs_dir, args.videoname, not args.without_text, args.text_weight)
    print(f"Saved Omni vector: {path}; shape={vector.shape}")


if __name__ == "__main__":
    main()
