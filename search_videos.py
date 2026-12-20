"""Search titles and audiovisual descriptions using native Omni text features."""

import argparse
from pathlib import Path
import re

import torch

from text_embeddings import PROJECT_DIR, build_video_text, encode_text
from feature_schema import validate_payload
from semantic_ranking import HybridTextIndex


def load_records(embs_dir):
    records = []
    for path in sorted(Path(embs_dir).glob("text_*.pth")):
        record = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(record, dict):
            raise ValueError(f"Invalid text embedding: {path}. Rebuild with text_embeddings.py.")
        validate_payload(record, "text")
        expected_text = build_video_text(record.get("title"), record.get("description"))
        vector = record.get("embedding")
        if (
            record.get("text") != expected_text
            or not isinstance(record.get("model"), str)
            or not record["model"]
            or not isinstance(record.get("video_path"), str)
            or not record["video_path"]
            or not torch.is_tensor(vector)
            or vector.ndim != 1 or vector.numel() == 0
            or not torch.isfinite(vector).all() or vector.norm() <= 0
        ):
            raise ValueError(f"Invalid text embedding: {path}. Rebuild with text_embeddings.py.")
        records.append(record)
    if not records:
        raise FileNotFoundError(f"No text_*.pth features in {embs_dir}. Run generate_all_vectors.py first.")
    return records


def search(query, records, top_k=5, mode="semantic"):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("The English search query must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if not records:
        raise ValueError("The search index is empty.")

    if mode == "keyword":
        terms = set(re.findall(r"\w+", query.lower()))
        if not terms:
            raise ValueError("Enter at least one keyword.")
        ranked = []
        for record in records:
            words = set(re.findall(r"\w+", f"{record['title']} {record['description']}".lower()))
            if terms.issubset(words):
                title_words = set(re.findall(r"\w+", record["title"].lower()))
                ranked.append((1.0 + len(terms & title_words) / len(terms), record))
    elif mode in ("semantic", "semantic_raw"):
        models = {record["model"] for record in records}
        dimensions = {record["embedding"].numel() for record in records}
        revisions = {record.get("revision") for record in records}
        signatures = {record.get("feature_signature") for record in records if record.get("feature_signature")}
        if len(models) != 1 or len(dimensions) != 1 or len(revisions) != 1 or len(signatures) > 1:
            raise ValueError("All indexed text features must use the same model and dimension. Rebuild the index.")
        query_embedding = encode_text(query.strip(), model_name=records[0]["model"], revision=records[0].get("revision"))
        if query_embedding.ndim != 1 or query_embedding.numel() not in dimensions or not torch.isfinite(query_embedding).all() or query_embedding.norm() <= 0:
            raise ValueError("Query and indexed text embeddings are incompatible.")
        if mode == "semantic":
            return HybridTextIndex(records).rank(query, query_embedding, top_k)
        corpus = torch.stack([record["embedding"].float() for record in records])
        corpus = torch.nn.functional.normalize(corpus, dim=1)
        query_embedding = torch.nn.functional.normalize(query_embedding.float(), dim=0)
        scores = corpus @ query_embedding
        ranked = [(float(score), record) for score, record in zip(scores, records)]
    else:
        raise ValueError("Search mode must be 'semantic', 'semantic_raw', or 'keyword'.")

    ranked.sort(key=lambda item: (-item[0], item[1]["video_path"]))
    return [dict(record, score=score) for score, record in ranked[:top_k]]


def main():
    parser = argparse.ArgumentParser(description="Search videos using Omni title/description features.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=("semantic", "semantic_raw", "keyword"), default="semantic")
    parser.add_argument("--embs-dir", type=Path, default=PROJECT_DIR / "embs")
    args = parser.parse_args()
    try:
        results = search(args.query, load_records(args.embs_dir), args.top_k, args.mode)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if not results:
        print("No matching videos.")
    for rank, result in enumerate(results, 1):
        video_path = Path(result["video_path"])
        if not video_path.is_absolute():
            video_path = PROJECT_DIR / video_path
        print(f"{rank}. {result['title']} (score={result['score']:.4f})")
        print(f"   Video: {video_path}")
        print(f"   Description: {result['description']}")


if __name__ == "__main__":
    main()
