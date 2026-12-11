"""Shared definition and provenance checks for Omni features (no model loading)."""

import hashlib
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
PIPELINE_ID = "qwen25omni3b_native_av_text_v1"
DIMENSIONS = {"video": 2048, "audio": 2048, "text": 2048, "fused": 6144}
DEFAULT_SPEC = dict(
    chunk_seconds=8.0, frames_per_chunk=4, frame_size=224,
    audio_sampling_rate=16000, caption_max_new_tokens=96,
    text_chunk_tokens=512, attention="sdpa", precision="bfloat16",
    video_pooling="duration_weighted_mean_of_native_projected_token_means",
    audio_pooling="sample_weighted_mean_of_native_projected_token_means",
    text_pooling="token_weighted_mean_of_final_text_hidden_states_no_chat_template",
    caption_prompt="Describe the visible actions, objects, and audible sounds in this video segment in concise English. Distinguish what is seen from what is heard. Do not invent details.",
)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(config):
    return fingerprint(dict(pipeline_id=PIPELINE_ID, model=MODEL_ID,
                            revision=config["revision"], spec=config["spec"]))


def unit_vector(value, dimension):
    import torch
    if not torch.is_tensor(value):
        raise ValueError("Expected a tensor feature.")
    value = value.detach().cpu().float().reshape(-1)
    if value.numel() != dimension or not torch.isfinite(value).all() or value.norm() <= 0:
        raise ValueError(f"Invalid {dimension}-D model output.")
    return value / value.norm()


def validate_payload(payload, kind, source_sha256=None, title=None, config=None):
    import torch
    if not isinstance(payload, dict) or payload.get("pipeline_id") != PIPELINE_ID:
        raise ValueError("Legacy or unknown features; regenerate with Qwen2.5-Omni-3B.")
    if payload.get("model") != MODEL_ID or not payload.get("revision") or not payload.get("feature_signature"):
        raise ValueError("Missing or incompatible model provenance.")
    if not payload.get("source_sha256"):
        raise ValueError("Missing source hash.")
    if source_sha256 is not None and payload["source_sha256"] != source_sha256:
        raise ValueError("Source video changed; regenerate its features.")
    if config is not None and payload["feature_signature"] != signature(config):
        raise ValueError("Feature settings or model revision changed.")
    if kind == "captions":
        if not isinstance(payload.get("description"), str) or not payload["description"].strip():
            raise ValueError("Empty Omni description.")
    else:
        vector = payload.get("embedding")
        if not torch.is_tensor(vector) or vector.shape != (DIMENSIONS[kind],):
            raise ValueError(f"Expected {DIMENSIONS[kind]}-D {kind} feature.")
        if not torch.isfinite(vector).all() or abs(vector.norm().item() - 1) > 1e-4:
            raise ValueError("Feature must be finite and L2-normalized.")
    if kind == "text":
        for key in ("filename", "video_path", "title", "description", "text"):
            if not isinstance(payload.get(key), str) or not payload[key].strip():
                raise ValueError(f"Text feature missing {key}.")
        expected = f"Title: {payload['title'].strip()}\nDescription: {payload['description'].strip()}"
        if payload["text"] != expected or (title is not None and payload["title"] != title):
            raise ValueError("Title/description changed; regenerate text features.")
    return payload


def validate_components(payloads, source_sha256=None, title=None):
    for kind, payload in payloads.items():
        validate_payload(payload, kind, source_sha256, title)
    for field in ("source_sha256", "model", "revision", "feature_signature"):
        if len({payload[field] for payload in payloads.values()}) != 1:
            raise ValueError(f"Components have mismatched {field}.")
