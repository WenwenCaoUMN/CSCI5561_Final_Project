"""Video-to-video search using real composite embeddings, with optional extraction."""

import argparse
import hashlib
import os
from pathlib import Path
import threading
import uuid

from flask import Flask, jsonify, request, send_file
from werkzeug.utils import secure_filename

from search_window import PreviewCache
from text_embeddings import PROJECT_DIR
from video_similarity import CompositeLibrary, ExtractionRuntime


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def public_record(record):
    return dict(id=record["id"], title=record["title"], description=record.get("description", ""),
                category=record["category"], format=record["format"], group=record["group"],
                filename=record["path"].name, has_description=bool(record.get("description")),
                indexed=record.get("vector") is not None, can_prepare=bool(record.get("components_ready")), source_label="Video + audio + text")


def create_app(project_dir=PROJECT_DIR, runtime=None):
    root = Path(project_dir).resolve()
    app = Flask(__name__, static_folder="search_ui", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
    library = CompositeLibrary(root)
    runtime = runtime or ExtractionRuntime(root)
    previews = PreviewCache(root / ".search_cache")
    uploads, jobs = {}, {}
    job_lock = threading.Lock()
    active_job = [None]

    def get_record(identifier):
        if identifier in uploads:
            return uploads[identifier]
        return library.get(identifier)

    def state():
        records = library.all()
        originals = [record for record in records if record["group"] == "Original"]
        return dict(total=len(records), indexed=sum(record["vector"] is not None for record in records),
                    originals=len(originals), indexed_originals=sum(record["vector"] is not None for record in originals),
                    invalid=sum(bool(record["error"]) for record in records), dimension=6144,
                    runtime_configured=runtime.available,
                    can_build=runtime.available or any(record["components_ready"] and record["vector"] is None for record in records))

    def start_job(task):
        with job_lock:
            if active_job[0] and jobs[active_job[0]]["state"] == "running":
                raise ValueError("Another operation is running. Wait for it to finish.")
            identifier = uuid.uuid4().hex
            job = dict(id=identifier, state="running", message="Preparing…")
            jobs[identifier], active_job[0] = job, identifier
        def run():
            try:
                task(job)
                job["state"] = "done"
            except Exception as exc:
                job.update(state="failed", message=str(exc))
        threading.Thread(target=run, daemon=True).start()
        return identifier

    @app.get("/")
    def index():
        return app.send_static_file("video.html")

    @app.get("/api/status")
    def status():
        return jsonify(state())

    @app.get("/api/library")
    def catalog():
        return jsonify(videos=[public_record(record) for record in library.all()], **state())

    @app.post("/api/build-index")
    def build_index():
        payload = request.get_json(silent=True) or {}
        scope = payload.get("scope", "originals")
        if scope not in ("originals", "all"):
            raise ValueError("Choose originals or all videos.")
        pending = [record for record in library.all() if record["vector"] is None and (scope == "all" or record["group"] == "Original")]
        if not pending:
            raise ValueError("All videos in this scope are already indexed.")
        if not runtime.available and any(not record["components_ready"] for record in pending):
            raise ValueError("Video/audio/text features are missing. Configure the Qwen2.5-Omni runtime or generate embeddings first.")
        def build(job):
            for index, record in enumerate(pending, 1):
                job["message"] = f"Indexing {index}/{len(pending)}: {record['title']}"
                library.ensure_vector(record, runtime)
            job.update(message=f"Indexed {len(pending)} videos.", status=state())
        return jsonify(job_id=start_job(build)), 202

    @app.post("/api/search")
    def query():
        payload = request.form if request.files else request.get_json(silent=True)
        if not payload:
            raise ValueError("Choose a library video or upload an MP4/MOV file.")
        scope = payload.get("scope", "originals")
        if scope not in ("originals", "all"):
            raise ValueError("Choose originals or all videos.")
        candidates = [record for record in library.all() if record["vector"] is not None and (scope == "all" or record["group"] == "Original")]
        if not candidates:
            raise ValueError("No composite embeddings are indexed yet. Build the index before searching.")
        output_root = None
        uploaded = request.files.get("video")
        if uploaded:
            name = secure_filename(uploaded.filename or "")
            if Path(name).suffix.lower() not in (".mp4", ".mov"):
                raise ValueError("Upload an MP4 or MOV video.")
            identifier = uuid.uuid4().hex
            output_root = root / ".search_cache" / "queries" / identifier
            output_root.mkdir(parents=True)
            path = output_root / name
            uploaded.save(path)
            if path.stat().st_size == 0:
                raise ValueError("The uploaded video is empty.")
            # Reuse an indexed query only when the actual bytes match, not its name.
            same_size = [record for record in library.all() if record["path"].stat().st_size == path.stat().st_size]
            digest = file_digest(path) if same_size else None
            record = None
            for candidate in same_size:
                if file_digest(candidate["path"]) == digest:
                    record = candidate
                    output_root = None
                    break
            if record is None:
                record = dict(id=identifier, path=path, stem=path.stem, title=payload.get("title", "").strip() or "Query video",
                              description="", category="Uploaded query", group="Uploaded", format=path.suffix[1:].upper(), vector=None)
                uploads[identifier] = record
        else:
            record = library.get(payload.get("query_id", ""))
        if record["vector"] is None and not runtime.available and not record.get("components_ready"):
            raise RuntimeError("This query has no composite embedding. New external videos require a configured CUDA/BF16 GPU runtime. Generate its features in Colab or configure --model-python with a compatible GPU environment. Indexed library videos can still be searched locally.")
        def retrieve(job):
            job["message"] = "Preparing query video/audio/text embedding…"
            vector = library.ensure_vector(record, runtime, output_root)
            job["message"] = "Comparing composite embeddings…"
            matches = library.nearest(vector, query_id=record["id"], scope=scope)
            results = [dict(public_record(match), score=match["score"]) for match in matches]
            job.update(message=f"Found {len(results)} closest videos.", results=results, query=public_record(record), status=state())
        return jsonify(job_id=start_job(retrieve)), 202

    @app.get("/api/jobs/<identifier>")
    def job_status(identifier):
        if identifier not in jobs:
            raise FileNotFoundError("Operation not found.")
        return jsonify(jobs[identifier])

    @app.get("/api/video/<identifier>")
    def video(identifier):
        return send_file(previews.build(get_record(identifier)["path"], force=request.args.get("compatible") == "1"),
                         mimetype="video/mp4", conditional=True)

    @app.get("/api/poster/<identifier>")
    def poster(identifier):
        return send_file(previews.build(get_record(identifier)["path"], poster=True), mimetype="image/jpeg", conditional=True)

    @app.get("/api/download/<identifier>")
    def download(identifier):
        return send_file(get_record(identifier)["path"], as_attachment=True, conditional=True)

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(FileNotFoundError)
    def missing(error):
        return jsonify(error=str(error)), 404

    @app.errorhandler(RuntimeError)
    def failed(error):
        return jsonify(error=str(error)), 503

    @app.errorhandler(PermissionError)
    def permission_denied(error):
        app.logger.error("Upload/cache access denied: %s", error)
        return jsonify(error="The server cannot write its upload/cache folder. Restart the project service with write access to .search_cache."), 503

    @app.errorhandler(500)
    def unexpected_failure(error):
        return jsonify(error="The video search server encountered an internal error. Check the server log for details."), 500

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="The query video must be smaller than 512 MB."), 413

    return app


def main():
    parser = argparse.ArgumentParser(description="Video-to-video search using composite embeddings.")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--model-python", type=Path)
    parser.add_argument("--min-vram-gb", type=float, default=20)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".model_cache" / "huggingface"))
    runtime = ExtractionRuntime(PROJECT_DIR, args.model_python, args.min_vram_gb)
    url = f"http://127.0.0.1:{args.port}"
    if args.open_browser:
        def open_when_ready():
            import time
            import urllib.request
            import webbrowser
            for _ in range(50):
                try:
                    with urllib.request.urlopen(url, timeout=1):
                        webbrowser.open(url)
                        return
                except OSError:
                    time.sleep(0.2)
        threading.Thread(target=open_when_ready, daemon=True).start()
    print(f"Video-to-video search: {url}", flush=True)
    create_app(runtime=runtime).run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
