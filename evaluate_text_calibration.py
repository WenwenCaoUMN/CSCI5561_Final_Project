"""Measure corpus-only calibration of existing Omni text embeddings."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import collections
import json
from pathlib import Path
import time
import numpy as np
import torch
from search_videos import load_records
from text_embeddings import encode_text

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "semantic_diagnostics_20261218"
QUERIES = [
    ("water", "Pouring Water", "development"), ("keyboard", "Typing", "development"),
    ("turning pages", "Turning pages", "development"), ("stirring", "Stirring", "development"),
    ("crumpling paper", "Crumpling paper", "development"), ("fast movement", "Fast movement", "development"),
    ("pouring liquid into a glass", "Pouring Water", "validation"),
    ("hands typing on a laptop", "Typing", "validation"),
    ("flipping through a book", "Turning pages", "validation"),
    ("mixing with a spoon", "Stirring", "validation"),
    ("squeezing a sheet of paper", "Crumpling paper", "validation"),
    ("rapid hand motion", "Fast movement", "validation"),
    ("a kettle filling a cup", "Pouring Water", "validation"),
    ("pressing computer keys", "Typing", "validation"),
    ("reading and changing pages", "Turning pages", "validation"),
    ("swirling a spoon in a container", "Stirring", "validation"),
    ("a person crushing paper", "Crumpling paper", "validation"),
    ("moving an object quickly", "Fast movement", "validation"),
]

def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records(ROOT / "embs")
    unique = {}
    for record in records:
        base = __import__("re").sub(r"_(vis_aud_d|vis_d|aud_d)$", "", Path(record["video_path"]).stem)
        unique.setdefault(base, []).append(record["embedding"].double().numpy())
    # Each source recording receives equal weight, irrespective of variant count.
    X = np.stack([record["embedding"].double().numpy() for record in records])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    representatives = np.stack([np.mean(values, axis=0) for values in unique.values()])
    mean = representatives.mean(axis=0)
    _, singular, V = np.linalg.svd(representatives - mean, full_matrices=False)
    cache_path = OUT / "calibration_query_vectors.pth"
    cache = torch.load(cache_path, weights_only=True) if cache_path.is_file() else {}
    styles = {"raw": lambda q: q, "video": lambda q: f"A video of {q}.",
              "description": lambda q: f"Title: {q}\nDescription: The video shows {q}."}
    for query, _, _ in QUERIES:
        for style, template in styles.items():
            text = template(query)
            if text not in cache:
                cache[text] = encode_text(text, model_name=records[0]["model"], revision=records[0]["revision"])
                torch.save(cache, cache_path)
        print(f"Encoded {query}", flush=True)
    def transform(values, method):
        if method == "raw":
            result = values.copy()
        elif method == "center":
            result = values - mean
        elif method.startswith("abtt"):
            result = values - mean
            basis = V[:int(method[-1])]
            result = result - (result @ basis.T) @ basis
        elif method == "remove_mean_direction":
            direction = mean / np.linalg.norm(mean)
            result = values - (values @ direction[:, None]) * direction
        elif method.startswith("whiten"):
            result = values - mean
            variance = singular**2 / max(1, len(representatives)-1)
            ridge = float(method.split("_")[1]) * variance.max()
            result = (result @ V.T) / np.sqrt(variance + ridge)
        return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)
    methods = ["raw", "center", "remove_mean_direction", "abtt1", "abtt3", "whiten_0.1", "whiten_1.0"]
    details, aggregates = [], []
    for method in methods:
        corpus = transform(X, method)
        for style, template in styles.items():
            Q = np.stack([cache[template(q)].double().numpy() for q, _, _ in QUERIES])
            scores = transform(Q, method) @ corpus.T
            for index, (query, expected, split) in enumerate(QUERIES):
                order = sorted(range(len(records)), key=lambda j: (-scores[index,j],records[j]["video_path"]))
                seen, order_unique = set(), []
                for j in order:
                    stem = __import__("re").sub(r"_(vis_aud_d|vis_d|aud_d)$", "", Path(records[j]["video_path"]).stem)
                    if stem not in seen:
                        seen.add(stem)
                        order_unique.append(j)
                rank = next(k+1 for k,j in enumerate(order_unique) if expected.lower() == Path(records[j]["video_path"]).parent.name.lstrip("0123456789 ").lower())
                details.append(dict(method=method, style=style, split=split, query=query, expected=expected,
                                    rank=rank, top1=records[order_unique[0]]["filename"],
                                    top5=[records[j]["filename"] for j in order_unique[:5]]))
            for split in ("development", "validation"):
                subset = [r for r in details if r["method"] == method and r["style"] == style and r["split"] == split]
                aggregates.append(dict(method=method, style=style, split=split, queries=len(subset),
                    top1=sum(r["rank"]==1 for r in subset)/len(subset), top5=sum(r["rank"]<=5 for r in subset)/len(subset),
                    mrr=sum(1/r["rank"] for r in subset)/len(subset)))
    (OUT / "calibration_evaluation.json").write_text(json.dumps(dict(metrics=aggregates,queries=details),indent=2),encoding="utf-8")
    for row in aggregates:
        print(json.dumps(row),flush=True)
    # Evaluate the production search paths with the identical cached query vectors.
    # These are a small manual diagnostic set, not a held-out general benchmark.
    from unittest.mock import patch
    from search_videos import search
    hybrid_rows, production_metrics = [], []
    for mode in ("semantic_raw", "semantic"):
        for query, expected, split in QUERIES:
            with patch("search_videos.encode_text", return_value=cache[query]):
                results = search(query, records, top_k=len(records), mode=mode)
            rank = next(i+1 for i,r in enumerate(results)
                        if Path(r["video_path"]).parent.name.lstrip("0123456789 ").lower() == expected.lower())
            hybrid_rows.append(dict(mode=mode, query=query, expected=expected, split=split,
                rank=rank, top1=results[0]["filename"], top5=[r["filename"] for r in results[:5]]))
        for split in ("development", "validation"):
            subset = [r for r in hybrid_rows if r["mode"] == mode and r["split"] == split]
            metric = dict(mode=mode, split=split, queries=len(subset),
                top1=sum(r["rank"] == 1 for r in subset)/len(subset),
                top5=sum(r["rank"] <= 5 for r in subset)/len(subset),
                mrr=sum(1/r["rank"] for r in subset)/len(subset))
            production_metrics.append(metric)
            print(json.dumps(metric), flush=True)
    (OUT / "hybrid_evaluation.json").write_text(json.dumps(dict(
        scope="Manual topic-relevance diagnostic, not a general retrieval benchmark",
        model=records[0]["model"], revision=records[0]["revision"],
        metrics=production_metrics, queries=hybrid_rows), indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
