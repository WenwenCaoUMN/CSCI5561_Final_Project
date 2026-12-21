import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import text_embeddings as texts
import video2embeddings as extraction
import search_videos as retrieval
from make_vca_vector import make_vca_vector
from omni_fixtures import write_outputs


class TextFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "sample.MOV"
        self.video.write_bytes(b"video")
        self.record, self.config = write_outputs(self.root, self.video, "Pouring water")

    def test_title_and_description_required(self):
        self.assertEqual(texts.build_video_text(" Title ", " Description "), "Title: Title\nDescription: Description")
        for title, description in (("", "Description"), ("Title", ""), (None, "Description")):
            with self.assertRaises(ValueError):
                texts.build_video_text(title, description)

    def test_degraded_title_inherits_original(self):
        path = self.root / "titles.json"
        path.write_text(json.dumps({"sample": "My title"}))
        self.assertEqual(texts.get_video_title("sample_vis_aud_d.MOV", path), "My title")
        self.assertEqual(texts.get_video_title("sample_vis_d.MOV", path, "Override"), "Override")
        with self.assertRaises(ValueError):
            texts.get_video_title("missing.mp4", path)

    def test_fusion_layout_weight_and_audio_video_baseline(self):
        vector, video, audio = make_vca_vector("sample", self.root / "embs", text_weight=0.25)
        self.assertEqual(vector.shape, (6144,))
        for part, norm in zip(np.split(vector, 3), (1, 1, .25)):
            self.assertAlmostEqual(float(np.linalg.norm(part)), norm, places=5)
        zero, _, _ = make_vca_vector("sample", self.root / "embs", text_weight=0)
        self.assertTrue(np.all(zero[4096:] == 0))
        baseline, _, _ = make_vca_vector("sample", self.root / "embs", include_text=False, flatten=False)
        self.assertEqual(baseline.shape, (2, 2048))

    def test_invalid_features_and_weights_rejected(self):
        path = self.root / "embs/text_sample.pth"
        payload = torch.load(path, weights_only=True)
        for invalid in (torch.zeros(2048), torch.full((2048,), float("nan")), torch.ones(384)):
            torch.save(dict(payload, embedding=invalid), path)
            with self.assertRaises(ValueError):
                make_vca_vector("sample", self.root / "embs")
        for weight in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                make_vca_vector("sample", self.root / "embs", text_weight=weight)

    def test_single_video_cli_delegates_with_title(self):
        args = SimpleNamespace(video_path=self.video, videoname=None, output_root=self.root,
                               title="Custom title", titles_file=self.root / "unused.json",
                               device="cuda", min_vram_gb=20)
        with patch.object(extraction, "parse_args", return_value=args), patch.object(extraction.subprocess, "run") as run:
            extraction.main()
        command = run.call_args.args[0]
        self.assertIn("Custom title", command)
        self.assertIn(str(self.video.resolve()), command)

    def test_semantic_query_uses_same_revision_and_keyword_search(self):
        records = retrieval.load_records(self.root / "embs")
        with patch.object(retrieval, "encode_text", return_value=records[0]["embedding"]) as encode:
            result = retrieval.search("pouring", records)
        self.assertAlmostEqual(result[0]["score"], 1, places=5)
        self.assertEqual(encode.call_args.kwargs["revision"], "fixture-revision")
        self.assertEqual(len(retrieval.search("water", records, mode="keyword")), 1)
        bad = dict(records[0], revision="another-revision")
        with self.assertRaises(ValueError):
            retrieval.search("water", records + [bad])

    def test_raw_semantic_uses_only_cosine_and_keeps_degraded_versions(self):
        base = retrieval.load_records(self.root / "embs")[0]
        query_vector = torch.zeros(2048)
        query_vector[0] = 1
        degraded_vector = torch.zeros(2048)
        degraded_vector[:2] = torch.tensor([0.8, 0.6])
        other_vector = torch.zeros(2048)
        other_vector[1] = 1
        records = [dict(base, filename="sample.mp4", video_path="Videos/sample.mp4",
                        embedding=query_vector * 2),
                   dict(base, filename="sample_vis_d.mp4", video_path="Videos/sample_vis_d.mp4",
                        embedding=degraded_vector),
                   dict(base, filename="other.mp4", video_path="Videos/other.mp4", title="Keyboard",
                        description="A keyboard.", embedding=other_vector)]
        with patch.object(retrieval, "encode_text", return_value=query_vector * 3):
            for query in ("keyboard", "unseenword"):
                with self.subTest(query=query):
                    results = retrieval.search(query, records, top_k=3)
                    self.assertEqual([r["filename"] for r in results],
                                     ["sample.mp4", "sample_vis_d.mp4", "other.mp4"])
                    for result, expected in zip(results, (1.0, 0.8, 0.0)):
                        self.assertAlmostEqual(result["score"], expected, places=5)

    def test_fusion_cli_separates_baseline(self):
        script = Path(__file__).resolve().parents[1] / "make_vca_vector.py"
        base = [sys.executable, str(script), "--videoname", "sample", "--embs-dir", str(self.root / "embs"),
                "--output-dir", str(self.root / "vectors")]
        for flags in ([], ["--without-text"]):
            result = subprocess.run(base + flags, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(np.load(self.root / "vectors/vca_with_text_sample.npy").shape, (6144,))
        self.assertEqual(np.load(self.root / "vectors/vca_sample.npy").shape, (4096,))


if __name__ == "__main__":
    unittest.main()
