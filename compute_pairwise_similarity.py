"""Export 6144-D fused video-to-video cosine similarities without model inference."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from feature_schema import digest_file, signature, validate_payload
from make_vca_vector import load_components, verify_fused_metadata


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "video_similarity_20261218"


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "pipeline_config.json").read_text(encoding="utf-8"))
    records = sorted(manifest["videos"], key=lambda row: row["relative_path"].lower())
    stems = [row["stem"] for row in records]
    assert len(stems) == len(set(stems)) == manifest["count"]
    videos = {p.relative_to(ROOT).as_posix() for p in (ROOT / "Videos").rglob("*")
              if p.is_file() and p.suffix.lower() in (".mov", ".mp4")}
    assert videos == {row["relative_path"] for row in records}, "Manifest differs from video inventory"
    assert {p.name for p in (ROOT / "embs").glob("video_*.pth")} == {
        f"video_{stem}.pth" for stem in stems}, "Video embedding inventory mismatch"
    blocks = {kind: [] for kind in ("video", "audio", "text", "fused")}
    catalog, sources = [], {}
    for index, row in enumerate(records):
        source_hash = digest_file(ROOT / row["relative_path"])
        assert source_hash == row["source_sha256"], f"Source changed: {row['stem']}"
        payloads = load_components(row["stem"], ROOT / "embs", source_sha256=source_hash, title=row["title"])
        parts = []
        for kind, payload in payloads.items():
            validate_payload(payload, kind, config=config)
            vector = payload["embedding"].detach().cpu().numpy().astype(np.float64)
            vector /= np.linalg.norm(vector)
            blocks[kind].append(vector)
            parts.append(vector)
        fused_path = ROOT / "vcavectors" / f"vca_with_text_{row['stem']}.npy"
        metadata = verify_fused_metadata(fused_path, source_hash, row["title"], signature(config))
        for kind in payloads:
            assert metadata["components"][kind] == digest_file(ROOT / "embs" / f"{kind}_{row['stem']}.pth")
        fused = np.load(fused_path, allow_pickle=False).astype(np.float64)
        assert fused.shape == (6144,) and np.isfinite(fused).all() and np.linalg.norm(fused) > 0, "Invalid fused vector"
        fused /= np.linalg.norm(fused)
        expected = np.concatenate(parts)
        expected /= np.linalg.norm(expected)
        assert np.allclose(fused, expected, atol=1e-6), "Fused vector differs from components"
        blocks["fused"].append(fused)
        sources[row["stem"]] = dict(vector_path=fused_path.relative_to(ROOT).as_posix(),
                                    vector_sha256=metadata["vector_sha256"],
                                    source_sha256=source_hash, components=metadata["components"])
        catalog.append(dict(id=f"V{index + 1:03d}", stem=row["stem"], title=row["title"],
                            group=row["group"], path=row["relative_path"]))
    matrices = {}
    checks = {}
    for kind, values in blocks.items():
        features = np.stack(values)
        matrix = features @ features.T
        assert np.isfinite(matrix).all()
        assert np.allclose(matrix, matrix.T, atol=1e-12)
        assert np.allclose(np.diag(matrix), 1, atol=1e-12)
        assert matrix.min() >= -1 - 1e-12 and matrix.max() <= 1 + 1e-12
        matrix = np.clip(matrix, -1, 1)
        np.fill_diagonal(matrix, 1.0)
        matrices[kind] = matrix
        off = matrix[np.triu_indices(len(records), 1)]
        checks[kind] = dict(min=float(off.min()), max=float(off.max()), mean=float(off.mean()))
    assert np.allclose(matrices["fused"], sum(matrices[k] for k in ("video", "audio", "text")) / 3, atol=1e-6)
    pairs = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            cosine = float(matrices["fused"][i, j])
            pairs.append([catalog[i]["id"], catalog[j]["id"], stems[i], stems[j], cosine, 1.0-cosine])
    pairs.sort(key=lambda row: (-row[4], row[0], row[1]))
    headers = ["video_a_id", "video_b_id", "video_a", "video_b", "fused_cosine", "delta"]
    write_csv(OUTPUT / "all_pairs.csv", [headers, *pairs])
    # Keep the legacy video filename/key as an explicit alias of the fused matrix.
    for kind in ("video", "fused"):
        write_csv(OUTPUT / f"{kind}_similarity_matrix.csv", [["video", *stems],
                  *[[stem, *matrices["fused"][i].tolist()] for i, stem in enumerate(stems)]])
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), video_count=len(records),
                   group_counts={g: sum(r["group"] == g for r in records) for g in sorted({r["group"] for r in records})},
                   unique_pairs=len(pairs), matrix_shape=list(matrices["fused"].shape),
                   feature_kind="fused", embedding_dimension=6144,
                   model=config["model"], revision=config["revision"], feature_signature=signature(config),
                   input_manifest_sha256=digest_file(ROOT / "input_manifest.json"),
                   pipeline_config_sha256=digest_file(ROOT / "pipeline_config.json"),
                   matrix_aliases={"video": "fused"}, sources=sources,
                   method="cosine(a,b) = dot(a,b) / (norm(a)*norm(b)); float64 computation",
                   fused_method="Equal-weight normalized video/audio/text concatenation; cosine equals mean of component cosines",
                   diagonal=1, pair_table_order="Descending 6144-D fused cosine, excluding self-pairs and mirrored duplicates",
                   checks="All source hashes, component schemas/config, fused provenance, symmetry, unit diagonal, finite/range checks passed",
                   off_diagonal_statistics={"fused": checks["fused"]})
    (OUTPUT / "similarity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT / "workbook_data.json").write_text(json.dumps(dict(summary=summary, catalog=catalog,
        pair_headers=headers, pairs=pairs, matrices={k: matrices["fused"].tolist() for k in ("video", "fused")})), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "sources"}, indent=2))
    print("TOP 8 FUSED VIDEO PAIRS")
    for row in pairs[:8]:
        print(json.dumps(row, ensure_ascii=True))


if __name__ == "__main__":
    main()
