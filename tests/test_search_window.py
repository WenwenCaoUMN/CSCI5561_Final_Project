import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from search_window import PreviewCache, create_app
from omni_fixtures import write_outputs


class SearchWindowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        videos = self.root / "Videos" / "01 Action"
        videos.mkdir(parents=True)
        for index in range(6):
            (videos / f"clip_{index}.mp4").write_bytes(b"test-video-content")
        self.titles = {f"clip_{index}": f"Action {index}" for index in range(6)}
        (self.root / "video_titles.json").write_text(json.dumps(self.titles), encoding="utf-8")
        self.client = create_app(self.root).test_client()
        self.title_vectors = patch("search_window._title_vector", side_effect=lambda title, model, revision=None: torch.tensor([1., float(title[-1])]))
        self.query_vector = patch("search_videos.encode_text", return_value=torch.tensor([1., 0.]))
        self.title_vectors.start()
        self.query_vector.start()
        self.addCleanup(self.title_vectors.stop)
        self.addCleanup(self.query_vector.stop)

    def test_page_and_status_do_not_need_a_model(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'role="search"', page.data)
        self.assertIn(b'<option value="keyword"', page.data)
        self.assertIn(b'<option value="semantic_raw"', page.data)
        self.assertNotIn(b'<option value="semantic"', page.data)
        page.close()
        status = self.client.get("/api/status")
        self.assertEqual(status.json, {"count": 6, "described": 0})

    def test_search_returns_five_ranked_videos_and_labels_title_fallback(self):
        response = self.client.post("/api/search", json={"query": "action"})
        self.assertEqual(response.status_code, 200)
        results = response.json["results"]
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0]["title"], "Action 0")
        self.assertEqual([result["score"] for result in results], sorted((result["score"] for result in results), reverse=True))
        self.assertTrue(all(not result["has_description"] for result in results))
        self.assertFalse((self.root / "embs").exists())

    def test_keyword_mode_changes_results_without_loading_a_model(self):
        titles = dict(clip_0="Pouring water", clip_1="Typing keyboard", clip_2="Turning pages",
                      clip_3="Crumpling paper", clip_4="Stirring liquid", clip_5="Fast movement")
        (self.root / "video_titles.json").write_text(json.dumps(titles), encoding="utf-8")
        with patch("search_window._title_vector") as title_encoder, patch("search_videos.encode_text") as query_encoder:
            for query, stem in (("water", "clip_0"), ("typing", "clip_1"), ("pages", "clip_2"),
                                ("crumpling", "clip_3"), ("stirring", "clip_4"), ("movement", "clip_5")):
                response = self.client.post("/api/search", json={"query": query})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["mode"], "keyword")
                self.assertEqual([r["filename"] for r in response.json["results"]], [stem + ".mp4"])
                self.assertEqual(response.json["results"][0]["score_label"], "Keyword score")
            self.assertEqual(self.client.post("/api/search", json={"query": "unmatchedword"}).json["results"], [])
            title_encoder.assert_not_called()
            query_encoder.assert_not_called()

    def test_semantic_mode_is_explicit_and_invalid_mode_is_rejected(self):
        baseline = self.client.post("/api/search", json={"query": "action", "mode": "semantic_raw"})
        self.assertEqual(baseline.status_code, 200)
        self.assertEqual(baseline.json["mode"], "semantic_raw")
        self.assertEqual(baseline.json["results"][0]["score_label"], "Similarity")
        self.assertEqual(baseline.json["results"][0]["source_label"], "Title match")
        self.assertEqual(self.client.post("/api/search", json={"query": "action", "mode": "semantic"}).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"query": "action", "mode": "invalid"}).status_code, 400)

    def test_empty_query_and_unknown_file_are_rejected(self):
        for payload in ({"query": " "}, {"query": 1}, None):
            self.assertEqual(self.client.post("/api/search", json=payload).status_code, 400)
        self.assertEqual(self.client.get("/api/video/not-a-video").status_code, 404)
        self.assertEqual(self.client.get("/assets/../video_titles.json").status_code, 404)

    def test_raw_semantic_search_returns_original_and_degraded_as_separate_results(self):
        (self.root / "Videos/01 Action/clip_0_vis_d.mp4").write_bytes(b"degraded-video")
        response = self.client.post("/api/search", json={"query": "action", "mode": "semantic_raw"})
        self.assertEqual(response.status_code, 200)
        results = response.json["results"]
        self.assertEqual(len(results), 5)
        by_filename = {result["filename"]: result for result in results}
        self.assertIn("clip_0.mp4", by_filename)
        self.assertIn("clip_0_vis_d.mp4", by_filename)
        self.assertNotEqual(by_filename["clip_0.mp4"]["id"], by_filename["clip_0_vis_d.mp4"]["id"])

    def test_video_stream_supports_range_and_original_download(self):
        identifier = self.client.post("/api/search", json={"query": "action"}).json["results"][0]["id"]
        response = self.client.get(f"/api/video/{identifier}", headers={"Range": "bytes=0-3"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.data, b"test")
        self.assertEqual(response.headers["Content-Range"], "bytes 0-3/18")
        response.close()
        download = self.client.get(f"/api/download/{identifier}")
        self.assertIn("attachment", download.headers["Content-Disposition"])
        self.assertEqual(download.data, b"test-video-content")
        download.close()

    def test_saved_description_features_are_used_when_available(self):
        title, description = "Action 0", "A person performs an action."
        write_outputs(self.root, self.root / "Videos/01 Action/clip_0.mp4", title, description)
        vector = torch.zeros(2048)
        vector[0] = 1
        query_vector = torch.arange(1, 2049).float()
        query_vector /= query_vector.norm()
        with patch("search_window._title_vector", return_value=vector), patch("search_videos.encode_text", return_value=query_vector):
            response = self.client.post("/api/search", json={"query": "action"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["described"], 1)
        best = next(row for row in response.json["results"] if row["has_description"])
        self.assertTrue(best["has_description"])
        self.assertEqual(best["description"], description)

    def test_mov_preview_is_cached_without_modifying_original(self):
        source = self.root / "example.MOV"
        source.write_bytes(b"original")
        previews = PreviewCache(self.root / "cache")
        def transcode(command, **kwargs):
            Path(command[-1]).write_bytes(b"browser preview")
            return SimpleNamespace(returncode=0)
        with patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="ffmpeg"), patch("search_window.subprocess.run", side_effect=transcode) as conversion:
            output = previews.build(source)
            self.assertEqual(previews.build(source), output)
            self.assertEqual(conversion.call_count, 1)
            command = conversion.call_args.args[0]
            self.assertIn("0:a:0?", command)
        self.assertEqual(output.suffix, ".mp4")
        self.assertEqual(source.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
