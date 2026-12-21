"""Compare each original video with its three degraded versions using fused features."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from feature_schema import DIMENSIONS, digest_file, signature, validate_payload
from make_vca_vector import load_components, verify_fused_metadata


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "degradation_sensitivity_20261220"
TOPICS = [
    ("Pouring water", "pouring_water", ["reference_video", "different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Fast movement", "fast_movement", ["baseline", "angle", "background", "light", "focus", "music"]),
    ("Typing", "typing", ["reference_video", "different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Stirring", "stirring", ["baseline", "angle", "background", "light", "focus", "music"]),
    ("Crumpling paper", "crumpling_paper", ["reference_video", "different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Turning pages", "turning_pages", ["baseline", "angle", "background", "light", "focus", "music"]),
]
VIDEO_LABELS = ["Reference", "Camera angle", "Scene", "Lighting", "Zoom / focus", "Add music"]
CONDITIONS = [
    ("Visual degraded", "_vis_d", "visual"),
    ("Audio degraded", "_aud_d", "audio"),
    ("Visual + audio degraded", "_vis_aud_d", "dual"),
]


def main():
    manifest = json.loads((ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "pipeline_config.json").read_text(encoding="utf-8"))
    records = {record["stem"]: record for record in manifest["videos"]}
    if len(records) != len(manifest["videos"]) or len(records) != 144:
        raise ValueError("Expected 144 uniquely named input videos.")
    vectors, blocks, sources = {}, {}, {}

    def load(stem):
        if stem in vectors:
            return vectors[stem]
        record = records[stem]
        source_hash = digest_file(ROOT / record["relative_path"])
        if source_hash != record["source_sha256"]:
            raise ValueError(f"Video content differs from input manifest: {stem}")
        payloads = load_components(stem, ROOT / "embs", source_sha256=source_hash, title=record["title"])
        parts = []
        for kind in ("video", "audio", "text"):
            validate_payload(payloads[kind], kind, config=config)
            vector = payloads[kind]["embedding"].double().numpy()
            parts.append(vector / np.linalg.norm(vector))
        path = ROOT / "vcavectors" / f"vca_with_text_{stem}.npy"
        metadata = verify_fused_metadata(path, source_hash, record["title"], signature(config))
        for kind in payloads:
            if metadata["components"][kind] != digest_file(ROOT / "embs" / f"{kind}_{stem}.pth"):
                raise ValueError(f"Fused component hash mismatch: {stem}/{kind}")
        vector = np.load(path, allow_pickle=False).astype(np.float64)
        if vector.shape != (DIMENSIONS["fused"],) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 0:
            raise ValueError(f"Invalid fused vector: {stem}")
        vector /= np.linalg.norm(vector)
        expected = np.concatenate(parts)
        expected /= np.linalg.norm(expected)
        if not np.allclose(vector, expected, atol=1e-6, rtol=0):
            raise ValueError(f"Fused vector differs from its components: {stem}")
        vectors[stem], blocks[stem] = vector, parts
        sources[stem] = dict(video_path=record["relative_path"], source_sha256=source_hash,
                             vector_path=path.relative_to(ROOT).as_posix(),
                             vector_sha256=metadata["vector_sha256"], components=metadata["components"])
        return vector

    rows = []
    for topic_order, (topic, prefix, variants) in enumerate(TOPICS, 1):
        for video_order, (variant, label) in enumerate(zip(variants, VIDEO_LABELS), 1):
            original_stem = f"{prefix}_{variant}"
            if records[original_stem]["group"] != "original":
                raise ValueError(f"Expected an original video: {original_stem}")
            original = load(original_stem)
            for degradation_order, (degradation, suffix, group) in enumerate(CONDITIONS, 1):
                degraded_stem = original_stem + suffix
                if records[degraded_stem]["group"] != group:
                    raise ValueError(f"Incorrect degradation pairing: {degraded_stem}")
                degraded = load(degraded_stem)
                cosine = float(np.clip(original @ degraded, -1, 1))
                component_cosines = [float(a @ b) for a, b in zip(blocks[original_stem], blocks[degraded_stem])]
                if not np.isclose(cosine, np.mean(component_cosines), atol=1e-6, rtol=0):
                    raise ValueError("Fused cosine differs from the average component cosine.")
                rows.append(dict(topic_order=topic_order, topic=topic, video_order=video_order,
                                 video_label=label, source_variant=variant,
                                 degradation_order=degradation_order, degradation=degradation,
                                 original_stem=original_stem, degraded_stem=degraded_stem,
                                 cosine=cosine, delta=1.0-cosine,
                                 **{f"{kind}_cosine": value for kind, value in
                                    zip(("video", "audio", "text"), component_cosines)}))
    if len(rows) != 108 or len(vectors) != 144 or set(vectors) != set(records):
        raise ValueError("Expected 108 paired comparisons covering all 144 videos.")
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "original_degraded_pairs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        feature="Equal-weight video/audio/text concatenation, normalized before cosine comparison",
        dimension=DIMENSIONS["fused"], model=config["model"], revision=config["revision"],
        feature_signature=signature(config),
        pairing="Each original recording versus its own visual, audio, and dual degraded versions",
        metric="delta = 1 - cosine(original, degraded)",
        original_videos=36, compared_videos=144, matched_pairs=108,
        data_sha256=digest_file(csv_path), sources=sources,
        condition_ranges={label: dict(
            min_delta=min(row["delta"] for row in rows if row["degradation"] == label),
            max_delta=max(row["delta"] for row in rows if row["degradation"] == label))
            for label, _, _ in CONDITIONS},
    )
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: provenance[key] for key in
                     ("dimension", "original_videos", "compared_videos", "matched_pairs", "condition_ranges")}, indent=2))


if __name__ == "__main__":
    main()
