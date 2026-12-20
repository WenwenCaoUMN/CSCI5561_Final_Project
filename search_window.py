"""Local browser UI for the five closest videos; run with Python search_window.py."""

import argparse
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import subprocess
import threading

from flask import Flask, jsonify, request, send_file

from search_videos import load_records, search
from text_embeddings import DEFAULT_TEXT_MODEL, PROJECT_DIR, encode_text, load_titles
from feature_schema import digest_file


@lru_cache(maxsize=256)
def _title_vector(title, model, revision=None):
    # UI-only fallback. Never save title-only vectors as production text_*.pth.
    return encode_text(f"Title: {title}", model_name=model, revision=revision)


class VideoLibrary:
    def __init__(self, project_dir=PROJECT_DIR):
        self.root = Path(project_dir).resolve()
        self.videos_dir = self.root / "Videos"
        self.embs_dir = self.root / "embs"
        self.cache_dir = self.root / ".search_cache"
        self.lock = threading.RLock()
        self.signature = None
        self.records = []

    def refresh(self):
        with self.lock:
            videos = sorted(path for path in self.videos_dir.rglob("*")
                            if path.is_file() and path.suffix.lower() in (".mp4", ".mov"))
            titles_path = self.root / "video_titles.json"
            features = sorted(self.embs_dir.glob("text_*.pth"))
            inputs = [titles_path] + videos + features
            signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in inputs)
            if signature == self.signature:
                return
            titles = load_titles(titles_path)
            indexed = load_records(self.embs_dir) if features else []
            by_stem = {Path(record["filename"]).stem: record for record in indexed}
            models = {record["model"] for record in indexed}
            if len(models) > 1:
                raise ValueError("Rebuild text features with one text model before searching.")
            model = next(iter(models), DEFAULT_TEXT_MODEL)
            revisions = {record["revision"] for record in indexed}
            if len(revisions) > 1:
                raise ValueError("Rebuild text features with a single Omni checkpoint revision.")
            revision = next(iter(revisions), None)
            records = []
            for video in videos:
                resolved = video.resolve()
                if self.videos_dir.resolve() not in resolved.parents:
                    continue
                relative = video.relative_to(self.root).as_posix()
                identifier = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]
                if video.stem in by_stem:
                    record = dict(by_stem[video.stem])
                    base_stem = re.sub(r"_(vis_aud_d|vis_d|aud_d)$", "", video.stem)
                    title = titles.get(video.stem, titles.get(base_stem))
                    if record["source_sha256"] != digest_file(video) or record["title"] != title:
                        raise ValueError(f"Stale text features for {video.name}; regenerate them.")
                    record["has_description"] = True
                else:
                    base_stem = re.sub(r"_(vis_aud_d|vis_d|aud_d)$", "", video.stem)
                    title = titles.get(video.stem, titles.get(base_stem))
                    if not title:
                        raise ValueError(f"Add an English title for {video.stem} to video_titles.json.")
                    record = dict(title=title, description="", text=f"Title: {title}",
                                  model=model, revision=revision, embedding=None, has_description=False)
                record.update(id=identifier, video_path=relative, path=resolved,
                              category=video.parent.name.lstrip("0123456789 "), format=video.suffix[1:].upper())
                records.append(record)
            self.records = records
            self.signature = signature

    def status(self):
        self.refresh()
        with self.lock:
            described = sum(record["has_description"] for record in self.records)
            return dict(count=len(self.records), described=described)

    def find(self, query, mode="semantic"):
        self.refresh()
        with self.lock:
            for record in self.records:
                if mode in ("semantic", "semantic_raw") and record["embedding"] is None:
                    record["embedding"] = _title_vector(record["title"], record["model"], record.get("revision"))
            results = search(query, self.records, top_k=5, mode=mode)
            return [dict(id=record["id"], title=record["title"], description=record["description"],
                         score=record["score"], category=record["category"], format=record["format"],
                          has_description=record["has_description"], filename=record["path"].name,
                          score_label={"keyword": "Keyword score", "semantic": "Hybrid score", "semantic_raw": "Similarity"}[mode],
                          source_label=("Semantic + text matching" if record["has_description"] else "Semantic + title matching") if mode == "semantic" else ("Title + description" if record["has_description"] else "Title match"),
                          **({"semantic_score": record["semantic_score"], "lexical_score": record["lexical_score"],
                              "variant_count": record["variant_count"]} if mode == "semantic" else {}))
                    for record in results]

    def get(self, identifier):
        self.refresh()
        with self.lock:
            for record in self.records:
                if record["id"] == identifier:
                    return record
        raise FileNotFoundError("Video not found.")


class PreviewCache:
    def __init__(self, cache_dir):
        self.root = Path(cache_dir)
        self.lock = threading.Lock()

    def build(self, source, poster=False, force=False):
        source = Path(source)
        if not poster and source.suffix.lower() == ".mp4" and not force:
            return source
        fingerprint = f"{source.resolve()}:{source.stat().st_mtime_ns}:{source.stat().st_size}:v2"
        key = hashlib.sha256(fingerprint.encode()).hexdigest()[:24]
        destination = self.root / (key + (".jpg" if poster else ".mp4"))
        with self.lock:
            if destination.is_file():
                return destination
            import imageio_ffmpeg
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.stem + ".partial" + destination.suffix)
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
            if poster:
                command += ["-frames:v", "1", "-vf", "scale=640:-2", "-threads", "2"]
            else:
                # Use the primary track, excluding iPhone's auxiliary APAC audio.
                command += ["-map", "0:v:0", "-map", "0:a:0?", "-vf",
                            "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-threads", "2"]
            command.append(str(temporary))
            try:
                result = subprocess.run(command, capture_output=True, timeout=300,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode or not temporary.is_file() or temporary.stat().st_size == 0:
                    raise RuntimeError("Unable to prepare this video for browser playback. Download the original to open it locally.")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            return destination


def create_app(project_dir=PROJECT_DIR):
    app = Flask(__name__, static_folder="search_ui", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 8192
    library = VideoLibrary(project_dir)
    previews = PreviewCache(library.cache_dir)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        return jsonify(library.status())

    @app.post("/api/search")
    def run_search():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("query"), str) or not payload["query"].strip():
            return jsonify(error="Enter an English keyword or sentence to search."), 400
        mode = payload.get("mode", "keyword")
        if mode not in ("keyword", "semantic", "semantic_raw"):
            raise ValueError("Search mode must be keyword, semantic, or semantic_raw.")
        return jsonify(results=library.find(payload["query"], mode=mode), mode=mode, **library.status())

    @app.get("/api/video/<identifier>")
    def video(identifier):
        source = library.get(identifier)["path"]
        preview = previews.build(source, force=request.args.get("compatible") == "1")
        return send_file(preview, mimetype="video/mp4", conditional=True)

    @app.get("/api/poster/<identifier>")
    def poster(identifier):
        return send_file(previews.build(library.get(identifier)["path"], poster=True), mimetype="image/jpeg", conditional=True)

    @app.get("/api/download/<identifier>")
    def download(identifier):
        return send_file(library.get(identifier)["path"], as_attachment=True, conditional=True)

    @app.errorhandler(FileNotFoundError)
    def missing(error):
        return jsonify(error=str(error)), 404

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(RuntimeError)
    def failed(error):
        return jsonify(error=str(error)), 503

    return app


def main():
    parser = argparse.ArgumentParser(description="Open a local top-five video search UI.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open-browser", action="store_true", help="Open the search window in your default browser.")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".model_cache" / "huggingface"))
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
    print(f"Video search: {url}", flush=True)
    create_app().run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
