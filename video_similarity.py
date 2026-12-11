"""Catalog and cosine retrieval for the 6144-D native Omni pipeline."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import threading
from functools import lru_cache
import shutil

import numpy as np
import torch

from make_vca_vector import make_vca_vector, load_components, save_fused_vector, verify_fused_metadata
from text_embeddings import PROJECT_DIR
from feature_schema import DIMENSIONS, signature as feature_signature

FUSED_DIMENSION = DIMENSIONS["fused"]


def load_fused_vector(path, source_sha256=None, title=None, expected_signature=None):
    path = Path(path)
    if path.suffix == ".npy":
        vector = np.load(path, allow_pickle=False)
    else:
        vector = torch.load(path, map_location="cpu", weights_only=True)
        if torch.is_tensor(vector):
            vector = vector.detach().cpu().numpy()
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (FUSED_DIMENSION,):
        raise ValueError(f"Expected a {FUSED_DIMENSION}-D Qwen-pipeline vector: {path.name}")
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite composite vector: {path.name}")
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError(f"Zero composite vector: {path.name}")
    verify_fused_metadata(path, source_sha256, title, expected_signature)
    return vector / norm


def title_for_video(video, titles):
    stem = Path(video).stem
    base = re.sub(r"_(vis_aud_d|vis_d|aud_d)$", "", stem)
    return titles.get(stem, titles.get(base, base.replace("_", " ").capitalize()))


class ExtractionRuntime:
    def __init__(self, project_dir=PROJECT_DIR, python=None, min_vram_gb=20):
        self.project = Path(project_dir).resolve()
        self.python = str(Path(python).resolve()) if python else sys.executable
        self.min_vram_gb = min_vram_gb

    @property
    def available(self):
        return (Path(self.python).is_file() and (self.project / "generate_all_vectors.py").is_file()
                and self._probe(self.python, self.min_vram_gb))

    @staticmethod
    @lru_cache(maxsize=4)
    def _probe(python, min_vram_gb):
        code = ("import torch, torchvision; from transformers import Qwen2_5OmniThinkerForConditionalGeneration; "
                "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); "
                f"assert torch.cuda.get_device_properties(0).total_memory/1024**3 >= {float(min_vram_gb)!r}")
        try:
            return subprocess.run([python, "-c", code], capture_output=True, timeout=30,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def extract(self, video_path, title, output_root):
        if not Path(self.python).is_file() or not (self.project / "generate_all_vectors.py").is_file():
            raise RuntimeError("Qwen pipeline entry point is unavailable. Install its requirements and retry.")
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        pinned = self.project / "pipeline_config.json"
        target = output_root / "pipeline_config.json"
        if pinned.is_file() and pinned.resolve() != target.resolve():
            if target.is_file() and json.loads(target.read_text()) != json.loads(pinned.read_text()):
                raise ValueError("Query extraction settings differ from the library.")
            if not target.is_file():
                shutil.copy2(pinned, target)
        command = [self.python, str(self.project / "generate_all_vectors.py"),
                   "--project-dir", str(self.project), "--output-dir", str(output_root.resolve()),
                   "--video-path", str(Path(video_path).resolve()), "--title", title,
                   "--device", "cuda", "--min-vram-gb", str(self.min_vram_gb)]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(self.project) + os.pathsep + environment.get("PYTHONPATH", "")
        log_dir = output_root / ".search_cache" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{Path(video_path).stem}.log"
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=self.project, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError(f"Qwen pipeline extraction failed. See {log_path} for details.")


class CompositeLibrary:
    def __init__(self, project_dir=PROJECT_DIR):
        self.root = Path(project_dir).resolve()
        self.lock = threading.RLock()
        self.signature = None
        self.records = []

    def refresh(self):
        with self.lock:
            videos = sorted(path for path in (self.root / "Videos").rglob("*")
                            if path.is_file() and path.suffix.lower() in (".mp4", ".mov"))
            inputs = videos + sorted((self.root / "vcavectors").glob("vca_with_text_*"))
            inputs += sorted((self.root / "embs").glob("*.pth"))
            inputs += sorted((self.root / "videodesc").glob("*"))
            config_path = self.root / "pipeline_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else None
            expected_signature = feature_signature(config) if config else None
            if config_path.is_file():
                inputs.append(config_path)
            titles_path = self.root / "video_titles.json"
            if titles_path.is_file():
                inputs.append(titles_path)
            signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in inputs)
            if signature == self.signature:
                return
            titles = json.loads(titles_path.read_text(encoding="utf-8")) if titles_path.is_file() else {}
            stems = [video.stem for video in videos]
            if len(stems) != len(set(stems)):
                raise ValueError("Video filenames must have unique stems for composite embedding lookup.")
            records = []
            for video in videos:
                resolved = video.resolve()
                if (self.root / "Videos").resolve() not in resolved.parents:
                    continue
                relative = video.relative_to(self.root).as_posix()
                group = "Original"
                if "degraded" in video.relative_to(self.root / "Videos").parts:
                    group = {"visual": "Visual degraded", "audio": "Audio degraded", "dual": "Visual + audio degraded"}.get(video.parent.parent.name, "Degraded")
                record = dict(id=hashlib.sha256(relative.encode()).hexdigest()[:20], path=resolved,
                              video_path=relative, stem=video.stem, title=title_for_video(video, titles),
                              group=group, category=video.parent.name.lstrip("0123456789 "),
                              format=video.suffix[1:].upper(), vector=None, error=None, description="")
                record["source_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
                payloads = None
                text_path = self.root / "embs" / f"text_{video.stem}.pth"
                try:
                    payloads = load_components(video.stem, self.root / "embs", source_sha256=record["source_sha256"], title=record["title"])
                    if expected_signature and payloads["video"]["feature_signature"] != expected_signature:
                        raise ValueError("Components differ from library settings.")
                    description_path = self.root / "videodesc" / f"{video.stem}.txt"
                    if description_path.is_file() and description_path.read_text(encoding="utf-8").strip() != payloads["text"]["description"]:
                        raise ValueError("Description changed; rebuild text features.")
                    record["description"] = payloads["text"]["description"]
                    record["components_ready"] = True
                except (FileNotFoundError, ValueError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError):
                    record["components_ready"] = False
                for extension in (".npy", ".pth"):
                    candidate = self.root / "vcavectors" / f"vca_with_text_{video.stem}{extension}"
                    if candidate.is_file():
                        try:
                            record["vector"] = load_fused_vector(candidate, record["source_sha256"], record["title"], expected_signature)
                            metadata = verify_fused_metadata(candidate)
                            record["feature_signature"] = metadata["feature_signature"]
                            if text_path.is_file() and not record["components_ready"]:
                                raise ValueError("Component features are stale or incompatible.")
                            if payloads:
                                from feature_schema import digest_file
                                if any(metadata["components"][kind] != digest_file(self.root / "embs" / f"{kind}_{video.stem}.pth") for kind in payloads):
                                    raise ValueError("Composite no longer matches its component files.")
                        except (ValueError, OSError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError) as exc:
                            record["error"] = str(exc)
                            record["vector"] = None
                        break
                records.append(record)
            signatures = {record["feature_signature"] for record in records if record["vector"] is not None}
            if len(signatures) > 1:
                raise ValueError("Mixed Omni feature settings/revisions; rebuild a consistent index.")
            self.records, self.signature = records, signature

    def all(self):
        self.refresh()
        with self.lock:
            return list(self.records)

    def get(self, identifier):
        for record in self.all():
            if record["id"] == identifier:
                return record
        raise FileNotFoundError("Query video not found in the library.")

    def ensure_vector(self, record, runtime, output_root=None):
        if record.get("vector") is not None:
            return record["vector"]
        output_root = Path(output_root or self.root)
        embs = output_root / "embs"
        try:
            digest = hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
            make_vca_vector(record["stem"], embs, source_sha256=digest, title=record["title"])
        except (FileNotFoundError, ValueError, RuntimeError, TypeError):
            runtime.extract(record["path"], record["title"], output_root)
        vector, _, _ = make_vca_vector(record["stem"], embs, source_sha256=digest, title=record["title"])
        directory = output_root / "vcavectors"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"vca_with_text_{record['stem']}.npy"
        save_fused_vector(path, vector, embs, record["stem"])
        record["vector"] = load_fused_vector(path)
        return record["vector"]

    def nearest(self, vector, query_id=None, scope="originals", top_k=5):
        if scope not in ("originals", "all"):
            raise ValueError("Search scope must be originals or all.")
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (FUSED_DIMENSION,) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 0:
            raise ValueError(f"The query requires a valid {FUSED_DIMENSION}-D Omni embedding.")
        candidates = [record for record in self.all() if record["vector"] is not None and record["id"] != query_id
                      and (scope == "all" or record["group"] == "Original")]
        if not candidates:
            raise ValueError("No other indexed videos in this search scope. Build the composite index first.")
        query = vector / np.linalg.norm(vector)
        scores = np.stack([record["vector"] for record in candidates]) @ query
        order = sorted(range(len(candidates)), key=lambda index: (-float(scores[index]), candidates[index]["video_path"]))
        return [dict(candidates[index], score=float(np.clip(scores[index], -1, 1))) for index in order[:top_k]]
