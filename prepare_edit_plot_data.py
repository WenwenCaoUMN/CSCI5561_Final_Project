"""Prepare matched-condition edit deltas from current 6144-D fused video features."""

import csv
import json
from pathlib import Path
import statistics

from feature_schema import digest_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "edit_sensitivity_20261218"
SOURCE = ROOT / "outputs" / "video_similarity_20261218" / "workbook_data.json"
CONDITIONS = {"Original": "", "Visual degraded": "_vis_d", "Audio degraded": "_aud_d", "Dual degraded": "_vis_aud_d"}
TOPICS = [
    ("Pouring water", "pouring_water", "reference_video", ["different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Fast movement", "fast_movement", "baseline", ["angle", "background", "light", "focus", "music"]),
    ("Typing", "typing", "reference_video", ["different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Stirring", "stirring", "baseline", ["angle", "background", "light", "focus", "music"]),
    ("Crumpling paper", "crumpling_paper", "reference_video", ["different_angle", "different_scene", "lower_brightness", "zoom_in", "add_bgm"]),
    ("Turning pages", "turning_pages", "baseline", ["angle", "background", "light", "focus", "music"]),
]
LABELS = {"different_angle": "camera angle", "angle": "camera angle", "different_scene": "scene",
          "background": "scene", "lower_brightness": "lightling", "light": "lightling",
          "zoom_in": "zoom", "focus": "zoom", "add_bgm": "add music", "music": "add music"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    metadata = data["summary"]
    if metadata.get("feature_kind") != "fused" or metadata.get("embedding_dimension") != 6144:
        raise ValueError("Recompute pairwise similarities using 6144-D fused embeddings first.")
    for name in ("input_manifest", "pipeline_config"):
        if metadata[f"{name}_sha256"] != digest_file(ROOT / f"{name}.json"):
            raise ValueError(f"Stale similarity inputs: {name}; recompute pairwise similarities.")
    for stem, source in metadata["sources"].items():
        if source["vector_sha256"] != digest_file(ROOT / source["vector_path"]):
            raise ValueError(f"Stale fused vector: {stem}; recompute pairwise similarities.")
    lookup = {r["stem"]: i for i, r in enumerate(data["catalog"])}
    rows, summaries = [], []
    for topic_order, (topic, prefix, baseline, edits) in enumerate(TOPICS, 1):
        for edit_order, edit in enumerate(edits, 1):
            deltas = []
            for condition, suffix in CONDITIONS.items():
                reference = f"{prefix}_{baseline}{suffix}"
                target = f"{prefix}_{edit}{suffix}"
                i, j = lookup[reference], lookup[target]
                cosine = data["matrices"]["fused"][i][j]
                value = 1.0 - cosine
                assert -1e-12 <= value <= 2
                deltas.append(value)
                rows.append(dict(topic_order=topic_order, topic=topic, edit_order=edit_order,
                                 edit=LABELS[edit], source_edit=edit, condition=condition, reference=reference,
                                 edited=target, cosine=cosine, delta=value, embedding_dimension=6144))
            mean, sd = statistics.mean(deltas), statistics.stdev(deltas)
            summaries.append(dict(topic_order=topic_order, topic=topic, edit_order=edit_order,
                                  edit=LABELS[edit], n=len(deltas), mean=mean, sd=sd,
                                  mean_minus_sd=mean-sd, mean_plus_sd=mean+sd))
    assert len(rows) == 120 and len(summaries) == 30
    for edit in set(LABELS.values()):
        assert sum(r["edit"] == edit for r in rows) == 24
        assert len({r["topic"] for r in rows if r["edit"] == edit}) == 6
    write_csv(OUT / "edit_delta_observations.csv", rows)
    write_csv(OUT / "edit_delta_summary.csv", summaries)
    (OUT / "provenance.json").write_text(json.dumps(dict(
        feature_kind="fused", embedding_dimension=6144, source=SOURCE.relative_to(ROOT).as_posix(),
        source_sha256=digest_file(SOURCE), model=metadata["model"], revision=metadata["revision"],
        feature_signature=metadata["feature_signature"], source_created_utc=metadata["created_utc"],
        matched_pairs=len(rows), metric="delta = 1 - cosine(original, edited), within the same condition; original is the baseline recording",
        observations_sha256=digest_file(OUT / "edit_delta_observations.csv")), indent=2)+"\n", encoding="utf-8")
    print(f"Prepared {len(rows)} matched-condition observations and {len(summaries)} mean/SD summaries.")
    print(f"Maximum mean + SD: {max(r['mean_plus_sd'] for r in summaries):.6f}")


if __name__ == "__main__":
    main()
