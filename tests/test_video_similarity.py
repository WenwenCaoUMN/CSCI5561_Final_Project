import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from video_similarity import CompositeLibrary, ExtractionRuntime, FUSED_DIMENSION, load_fused_vector
from video_search_window import create_app
from omni_fixtures import write_outputs


def composite(visual, audio, text):
    blocks = []
    for size, cosine in ((2048, visual), (2048, audio), (2048, text)):
        block = np.zeros(size, dtype=np.float32)
        block[0], block[1] = cosine, np.sqrt(max(0, 1 - cosine * cosine))
        blocks.append(block)
    return np.concatenate(blocks)


class VideoSimilarityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.videos = self.root / "Videos" / "01 Action"
        self.vectors = self.root / "vcavectors"
        self.videos.mkdir(parents=True)
        self.vectors.mkdir()
        self.titles = {}
        for index in range(7):
            (self.videos / f"clip_{index}.mp4").write_bytes(f"unique-video-bytes-{index}".encode())
            self.titles[f"clip_{index}"] = f"Video {index}"
            vector = composite(1, 1, 1) if index == 0 else composite(1-index/10, 1-index/10, 1-index/10)
            write_outputs(self.root, self.videos / f"clip_{index}.mp4", self.titles[f"clip_{index}"], vector=vector)
        (self.root / "video_titles.json").write_text(json.dumps(self.titles), encoding="utf-8")
        self.library = CompositeLibrary(self.root)
        self.client = create_app(self.root).test_client()

    def wait_for_job(self, identifier):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/jobs/{identifier}").json
            if job["state"] != "running":
                return job
            time.sleep(.01)
        self.fail("Test job did not finish")

    def test_full_vector_ordering_excludes_query_and_limits_to_five(self):
        query = next(record for record in self.library.all() if record["stem"] == "clip_0")
        results = self.library.nearest(query["vector"], query["id"])
        self.assertEqual([record["stem"] for record in results], [f"clip_{i}" for i in range(1, 6)])
        self.assertNotIn(query["id"], [record["id"] for record in results])
        self.assertAlmostEqual(results[0]["score"], .9, places=5)

    def test_visual_and_audio_can_outweigh_text_similarity(self):
        write_outputs(self.root, self.videos / "clip_1.mp4", "Video 1", vector=composite(1, 1, 0))
        write_outputs(self.root, self.videos / "clip_2.mp4", "Video 2", vector=composite(0, 0, 1))
        query = next(record for record in self.library.all() if record["stem"] == "clip_0")
        results = self.library.nearest(query["vector"], query["id"], top_k=6)
        ids = [record["stem"] for record in results]
        self.assertLess(ids.index("clip_1"), ids.index("clip_2"))

    def test_degraded_query_uses_its_own_vector_and_original_scope(self):
        folder = self.root / "Videos" / "degraded" / "visual" / "01 Action"
        folder.mkdir(parents=True)
        (folder / "clip_0_vis_d.MOV").write_bytes(b"degraded-content")
        records = self.library.all()
        degraded = next(record for record in records if record["stem"] == "clip_0_vis_d")
        self.assertIsNone(degraded["vector"])
        self.assertEqual(degraded["title"], "Video 0")
        write_outputs(self.root, folder / "clip_0_vis_d.MOV", "Video 0", vector=composite(1,1,1))
        degraded = next(record for record in self.library.all() if record["stem"] == "clip_0_vis_d")
        results = self.library.nearest(degraded["vector"], degraded["id"])
        self.assertEqual(results[0]["stem"], "clip_0")
        self.assertTrue(all(record["group"] == "Original" for record in results))

    def test_invalid_or_non_composite_vectors_are_rejected(self):
        for value in (np.ones(384), np.ones(163840), np.zeros(FUSED_DIMENSION), np.full(FUSED_DIMENSION, np.nan)):
            path = self.root / "bad.npy"
            np.save(path, value)
            with self.assertRaises(ValueError):
                load_fused_vector(path)
        (self.vectors / "vca_with_text_clip_1.npy").write_bytes(b"")
        records = self.library.all()
        invalid = next(record for record in records if record["stem"] == "clip_1")
        self.assertIsNone(invalid["vector"])
        self.assertTrue(invalid["error"])

    def test_search_api_and_content_verified_upload(self):
        query = next(record for record in self.library.all() if record["stem"] == "clip_0")
        started = self.client.post("/api/search", json={"query_id":query["id"], "scope":"originals"})
        self.assertEqual(started.status_code, 202)
        job = self.wait_for_job(started.json["job_id"])
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(len(job["results"]), 5)
        self.assertEqual(job["results"][0]["filename"], "clip_1.mp4")
        content = query["path"].read_bytes()
        upload = self.client.post("/api/search", data={"scope":"originals", "video":(io.BytesIO(content), "renamed.MOV")})
        self.assertEqual(upload.status_code, 202)
        uploaded_job = self.wait_for_job(upload.json["job_id"])
        self.assertEqual(uploaded_job["state"], "done")
        self.assertEqual(uploaded_job["query"]["id"], query["id"])
        # A matching filename with different bytes cannot borrow its embedding.
        wrong = self.client.post("/api/search", data={"scope":"originals", "video":(io.BytesIO(b"other video"), "clip_0.mp4")})
        self.assertEqual(wrong.status_code, 503)
        self.assertIn("no composite embedding", wrong.json["error"])

    def test_upload_permission_failure_returns_actionable_json(self):
        with patch("pathlib.Path.mkdir", side_effect=PermissionError("blocked upload cache")):
            response = self.client.post("/api/search", data={"scope":"originals", "video":(io.BytesIO(b"new video"), "query.mp4")})
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.is_json)
        self.assertIn("cannot write", response.json["error"])

    def test_new_external_query_explains_gpu_requirement(self):
        response = self.client.post("/api/search", data={"scope":"originals", "video":(io.BytesIO(b"unindexed content"), "external.mp4")})
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.is_json)
        self.assertIn("CUDA/BF16", response.json["error"])

    def test_missing_vectors_do_not_fall_back_to_titles(self):
        for path in self.vectors.glob("*.npy"):
            path.unlink()
        status = self.client.get("/api/status").json
        self.assertEqual(status["indexed"], 0)
        self.assertFalse(status["runtime_configured"])
        response = self.client.post("/api/search", json={"query_id":"anything"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("No composite embeddings", response.json["error"])

    def test_build_from_existing_components_needs_no_video_model(self):
        (self.vectors / "vca_with_text_clip_6.npy").unlink()
        response = self.client.post("/api/build-index", json={"scope":"originals"})
        self.assertEqual(response.status_code, 202)
        job = self.wait_for_job(response.json["job_id"])
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(self.client.get("/api/status").json["indexed"], 7)

    def test_runtime_passes_paths_title_and_output_to_extractor(self):
        (self.root / "generate_all_vectors.py").touch()
        runtime = ExtractionRuntime(self.root, python=sys.executable, min_vram_gb=20)
        with patch("video_similarity.subprocess.run", return_value=type("Result", (), {"returncode":0})()) as process:
            runtime.extract(self.videos / "clip_0.mp4", "Custom title", self.root)
        command = process.call_args.args[0]
        self.assertIn("--video-path", command)
        self.assertIn("--output-dir", command)
        self.assertIn("Custom title", command)
        self.assertEqual(process.call_args.kwargs["cwd"], self.root)


if __name__ == "__main__":
    unittest.main()
