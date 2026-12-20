"""Portable validation, native-input binding, and incremental export for text refresh."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile
import re

import numpy as np
import torch

from caption_policy import (TEXT_REFRESH_POLICY_ID, SUMMARY_PROMPT, SUMMARY_INPUT_TOKENS,
                            SUMMARY_MAX_NEW_TOKENS, validate_paragraph)
from feature_schema import (DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file, fingerprint,
                            signature, validate_payload)
from make_vca_vector import make_vca_vector, verify_fused_metadata
from omni_pipeline import atomic_json, collect_videos

ROOT = Path(__file__).resolve().parent
EXPORT_VERSION = 1


def policy_spec():
    from omni_features import CAPTION_CONSTRAINT, CAPTION_POLICY_ID, CAPTION_STOP_STRINGS
    return dict(policy_id=TEXT_REFRESH_POLICY_ID, segment_policy_id=CAPTION_POLICY_ID,
                segment_constraint=CAPTION_CONSTRAINT, stop_strings=CAPTION_STOP_STRINGS,
                summary_prompt=SUMMARY_PROMPT, summary_input_tokens=SUMMARY_INPUT_TOKENS,
                summary_max_new_tokens=SUMMARY_MAX_NEW_TOKENS,
                implementation_sha256={name: digest_file(ROOT/name) for name in ("caption_policy.py", "omni_features.py")})


def build_inputs(project):
    project = Path(project)
    config = json.loads((project/"pipeline_config.json").read_text(encoding="utf-8"))
    if config.get("pipeline_id") != PIPELINE_ID or config.get("model") != MODEL_ID or config.get("dimensions") != DIMENSIONS:
        raise ValueError("Native inputs must use the current Omni pipeline.")
    if not config.get("revision") or config["spec"]["precision"] != "bfloat16":
        raise ValueError("A pinned checkpoint and BF16 native inputs are required.")
    records = collect_videos(project)
    for record in records:
        record["native_sha256"] = {}
        for kind in ("video", "audio"):
            path = project/"embs"/f"{kind}_{record['stem']}.pth"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            validate_payload(payload, kind, record["source_sha256"], config=config)
            record["native_sha256"][kind] = digest_file(path)
    return dict(model=MODEL_ID, pipeline_id=PIPELINE_ID, config=config,
                feature_signature=signature(config), count=len(records), videos=records)


def make_run_manifest(inputs):
    result = dict(export_version=EXPORT_VERSION, inputs=inputs, policy=policy_spec())
    result["run_signature"] = fingerprint(result)
    return result


def validate_run_manifest(run):
    if run.get("export_version") != EXPORT_VERSION or run.get("policy", {}).get("policy_id") != TEXT_REFRESH_POLICY_ID:
        raise ValueError("Unsupported text-refresh version or caption policy.")
    if fingerprint({k:v for k,v in run.items() if k != "run_signature"}) != run.get("run_signature"):
        raise ValueError("Text-refresh manifest signature mismatch.")
    inputs = run["inputs"]
    if (inputs.get("model") != MODEL_ID or inputs.get("pipeline_id") != PIPELINE_ID
            or signature(inputs["config"]) != inputs.get("feature_signature")):
        raise ValueError("Incompatible model or native feature definition.")
    records = inputs["videos"]
    if not records or len(records) != inputs.get("count") or len({r["stem"] for r in records}) != len(records):
        raise ValueError("Invalid input count or duplicate video stems.")
    for record in records:
        path = PurePosixPath(record["relative_path"])
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", record["stem"])
                or path.is_absolute() or ".." in path.parts or "\\" in str(path) or ":" in str(path)
                or path.parts[0] != "Videos" or path.stem != record["stem"]
                or set(record["native_sha256"]) != {"video", "audio"}):
            raise ValueError("Unsafe or invalid video manifest record.")


def record_paths(stem):
    return [f"videodesc/{stem}.txt", f"videodesc/{stem}.json", f"embs/text_{stem}.pth",
            f"vcavectors/vca_with_text_{stem}.npy", f"vcavectors/vca_with_text_{stem}.json"]


def copy_native_inputs(project, output, records):
    project, output = Path(project), Path(output)
    (output/"embs").mkdir(parents=True, exist_ok=True)
    for record in records:
        for kind, expected in record["native_sha256"].items():
            name = f"{kind}_{record['stem']}.pth"
            source, target = project/"embs"/name, output/"embs"/name
            if digest_file(source) != expected:
                raise ValueError(f"Native input changed: {name}")
            if target.is_file():
                if digest_file(target) != expected:
                    raise ValueError(f"Native output copy was changed: {name}")
            else:
                temporary = target.with_name(target.name+".tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(target)


def validate_record(output, record, run, require_status=True):
    output = Path(output)
    config = run["inputs"]["config"]
    stem = record["stem"]
    caption = json.loads((output/"videodesc"/f"{stem}.json").read_text(encoding="utf-8"))
    description = (output/"videodesc"/f"{stem}.txt").read_text(encoding="utf-8").strip()
    validate_paragraph(description)
    validate_payload(caption, "captions", record["source_sha256"], config=config)
    if caption["description"] != description:
        raise ValueError(f"Description JSON/TXT mismatch: {stem}")
    expected_hash = hashlib.sha256(description.encode("utf-8")).hexdigest()
    for payload in (caption, torch.load(output/"embs"/f"text_{stem}.pth", map_location="cpu", weights_only=True)):
        refresh = payload.get("text_refresh", {})
        if (refresh.get("run_signature") != run["run_signature"]
                or refresh.get("policy_id") != TEXT_REFRESH_POLICY_ID
                or refresh.get("description_sha256") != expected_hash
                or refresh.get("assistant_authored_caption") is not False):
            raise ValueError(f"Missing, stale or incompatible text-refresh provenance: {stem}")
    for kind in ("video", "audio", "text"):
        path = output/"embs"/f"{kind}_{stem}.pth"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        validate_payload(payload, kind, record["source_sha256"], record["title"], config)
        if kind in ("video", "audio") and digest_file(path) != record["native_sha256"][kind]:
            raise ValueError(f"Native feature changed: {stem}/{kind}")
        if kind == "text" and payload["description"] != description:
            raise ValueError(f"Encoded description does not match final caption: {stem}")
    expected, _, _ = make_vca_vector(stem, output/"embs", source_sha256=record["source_sha256"], title=record["title"])
    path = output/"vcavectors"/f"vca_with_text_{stem}.npy"
    metadata = verify_fused_metadata(path, record["source_sha256"], record["title"], run["inputs"]["feature_signature"])
    actual = np.load(path, allow_pickle=False)
    if actual.shape != (DIMENSIONS["fused"],) or not np.allclose(actual, expected, atol=1e-6):
        raise ValueError(f"Composite differs from updated components: {stem}")
    for kind, checksum in metadata["components"].items():
        if checksum != digest_file(output/"embs"/f"{kind}_{stem}.pth"):
            raise ValueError(f"Stale composite component hash: {stem}/{kind}")
    if require_status:
        status = json.loads((output/".record_status"/f"{stem}.json").read_text(encoding="utf-8"))
        if status.get("run_signature") != run["run_signature"] or status.get("state") != "complete":
            raise ValueError(f"Incomplete record: {stem}")
        for name in record_paths(stem):
            if status["files"].get(name) != digest_file(output/name):
                raise ValueError(f"Completed output was modified: {name}")
    return description


def validate_dataset(output, run, records=None, require_status=True):
    records = run["inputs"]["videos"] if records is None else records
    results = []
    for record in records:
        try:
            validate_record(output, record, run, require_status=require_status)
            results.append(dict(stem=record["stem"], source=record["relative_path"], passed=True, errors=[]))
        except Exception as exc:
            results.append(dict(stem=record["stem"], source=record["relative_path"], passed=False, errors=[str(exc)]))
    return dict(pipeline_id=PIPELINE_ID, policy_id=TEXT_REFRESH_POLICY_ID, run_signature=run["run_signature"],
                expected=len(records), passed=sum(r["passed"] for r in results), failed=sum(not r["passed"] for r in results),
                run_total=run["inputs"]["count"], dimensions=DIMENSIONS, retrieval_tested=False, results=results)


def safe_members(archive, destination):
    destination = Path(destination).resolve()
    seen = set()
    for member in archive.infolist():
        name = member.filename
        path = PurePosixPath(name)
        if (not name or "\\" in name or ":" in name or path.is_absolute() or ".." in path.parts
                or stat.S_ISLNK(member.external_attr >> 16) or name.casefold() in seen):
            raise ValueError(f"Unsafe or duplicate ZIP member: {name}")
        target = (destination/name).resolve()
        if not target.is_relative_to(destination):
            raise ValueError(f"ZIP member escapes destination: {name}")
        seen.add(name.casefold())
        yield member


def export_results(output, archive_path):
    output, archive_path = Path(output), Path(archive_path)
    run = json.loads((output/"text_refresh_run.json").read_text(encoding="utf-8"))
    validate_run_manifest(run)
    report = validate_dataset(output, run)
    atomic_json(output/"validation_report.json", report)
    if report["failed"]:
        raise ValueError(f"Export requires the complete dataset: {report['passed']}/{report['expected']} passed.")
    names = [name for record in run["inputs"]["videos"] for name in record_paths(record["stem"])]
    names += ["pipeline_config.json", "input_manifest.json", "text_refresh_run.json", "validation_report.json"]
    if (output/"runtime_report.json").is_file():
        names.append("runtime_report.json")
    manifest = dict(export_version=EXPORT_VERSION, policy_id=TEXT_REFRESH_POLICY_ID,
                    run_signature=run["run_signature"], count=run["inputs"]["count"],
                    files={name:dict(sha256=digest_file(output/name), size_bytes=(output/name).stat().st_size) for name in names})
    atomic_json(output/"text_refresh_export.json", manifest)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name+".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names + ["text_refresh_export.json"]:
            archive.write(output/name, name)
    temporary.replace(archive_path)
    return manifest
