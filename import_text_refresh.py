"""Validate a Colab text-refresh ZIP and import with backups; no model loading."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

from feature_schema import digest_file
from omni_pipeline import atomic_json
from text_refresh_common import (EXPORT_VERSION, build_inputs, copy_native_inputs, record_paths,
                                  safe_members, validate_dataset, validate_run_manifest)
from caption_policy import TEXT_REFRESH_POLICY_ID

ROOT = Path(__file__).resolve().parent


def import_results(archive_path, project=ROOT, dry_run=False):
    project = Path(project).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    audit_root = project/"outputs"/"text_refresh_imports"/stamp
    stage, backup = audit_root/"staged", audit_root/"backup"
    stage.mkdir(parents=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = list(safe_members(archive, stage))
        names = {m.filename for m in members}
        if "text_refresh_export.json" not in names or "text_refresh_run.json" not in names:
            raise ValueError("This is not a text-refresh result archive.")
        manifest = json.loads(archive.read("text_refresh_export.json"))
        run = json.loads(archive.read("text_refresh_run.json"))
        validate_run_manifest(run)
        if (manifest.get("export_version") != EXPORT_VERSION or manifest.get("policy_id") != TEXT_REFRESH_POLICY_ID
                or manifest.get("run_signature") != run["run_signature"]
                or manifest.get("count") != run["inputs"]["count"]):
            raise ValueError("Result manifest is incompatible with the run manifest.")
        expected = {name for r in run["inputs"]["videos"] for name in record_paths(r["stem"])}
        expected |= {"pipeline_config.json", "input_manifest.json", "text_refresh_run.json", "validation_report.json"}
        if "runtime_report.json" in manifest["files"]:
            expected.add("runtime_report.json")
        if set(manifest["files"]) != expected or names != expected | {"text_refresh_export.json"}:
            raise ValueError("Archive has missing or unexpected files; native features cannot be imported.")
        for member in members:
            archive.extract(member, stage)
    for name, expected in manifest["files"].items():
        path = stage/name
        if path.stat().st_size != expected["size_bytes"] or digest_file(path) != expected["sha256"]:
            raise ValueError(f"Downloaded result failed checksum validation: {name}")
    config = json.loads((stage/"pipeline_config.json").read_text(encoding="utf-8"))
    if config != run["inputs"]["config"]:
        raise ValueError("Exported pipeline configuration differs from the encoded inputs.")
    local_inputs = build_inputs(project)
    if local_inputs != run["inputs"]:
        raise ValueError("Local videos, titles, checkpoint or native embeddings differ from the Colab inputs.")
    staged_manifest = json.loads((stage/"input_manifest.json").read_text(encoding="utf-8"))
    if staged_manifest != dict(count=run["inputs"]["count"], videos=run["inputs"]["videos"]):
        raise ValueError("Exported input list does not match this refresh run.")
    copy_native_inputs(project, stage, run["inputs"]["videos"])
    report = validate_dataset(stage, run, require_status=False)
    if report["failed"]:
        raise ValueError(f"Imported data failed validation: {report['results']}")
    atomic_json(stage/"validation_report.json", report)
    # Keep the existing native configuration and input manifest; replace derived outputs only.
    targets = [name for r in run["inputs"]["videos"] for name in record_paths(r["stem"])]
    targets += ["validation_report.json", "text_refresh_run.json", "text_refresh_export.json"]
    changed = [name for name in targets if not (project/name).is_file()
               or digest_file(project/name) != digest_file(stage/name)]
    audit = dict(archive=str(Path(archive_path).resolve()), run_signature=run["run_signature"],
                 videos=run["inputs"]["count"], validation=report, dry_run=dry_run, applied=False,
                 changed_files=changed, backup=str(backup))
    atomic_json(audit_root/"import_report.json", audit)
    if dry_run:
        return audit
    existed = {}
    for name in changed:
        target = (project/name).resolve()
        if not target.is_relative_to(project):
            raise ValueError("Import target escaped the project.")
        existed[name] = target.is_file()
        if existed[name]:
            (backup/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup/name)
    committed = []
    try:
        for name in changed:
            target = project/name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+".text_refresh.tmp")
            shutil.copyfile(stage/name, temporary)
            temporary.replace(target)
            committed.append(name)
        final = validate_dataset(project, run, require_status=False)
        if final["failed"]:
            raise ValueError("Final local consistency validation failed.")
    except Exception:
        for name in reversed(committed):
            if existed[name]:
                shutil.copy2(backup/name, project/name)
            else:
                target = (project/name).resolve()
                if target.is_relative_to(project):
                    target.unlink()
        raise
    audit["applied"] = True
    atomic_json(audit_root/"import_report.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--project-dir", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    audit = import_results(args.archive, args.project_dir, args.dry_run)
    print(f"Validated {audit['videos']} videos. Applied: {audit['applied']}; changed files: {len(audit['changed_files'])}.")
    print(f"Original files backed up under: {audit['backup']}")
    if audit["applied"]:
        print("Text and video search can now load the new results. Refresh the local search page.")


if __name__ == "__main__":
    main()
