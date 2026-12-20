import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

import omni_pipeline as pipeline
from feature_schema import MODEL_ID
from omni_fixtures import config, write_outputs
from search_videos import load_records
from search_window import VideoLibrary
from video_similarity import CompositeLibrary, load_fused_vector
from make_vca_vector import make_vca_vector
from omni_features import OmniEncoder, pool_text


class QwenPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.video = self.root / "Videos" / "clip.mp4"
        self.video.parent.mkdir()
        self.video.write_bytes(b"original video")
        (self.root / "video_titles.json").write_text(json.dumps({"clip": "Pouring water"}))
        self.record, self.config = write_outputs(self.root, self.video, "Pouring water")

    def test_native_omni_layout_and_validation(self):
        self.assertTrue(all(model == MODEL_ID for model in pipeline.MODELS.values()))
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.validate_all(self.root, [self.record], self.config)
        report = json.loads((self.root / "validation_report.json").read_text())
        self.assertEqual((report["passed"], report["failed"]), (1, 0))
        vector = np.load(self.root / "vcavectors/vca_with_text_clip.npy")
        self.assertEqual(vector.shape, (6144,))
        for block in np.split(vector, 3):
            self.assertAlmostEqual(float(np.linalg.norm(block)), 1, places=5)

    def test_generator_outputs_load_in_text_cli_and_ui(self):
        records = load_records(self.root / "embs")
        self.assertEqual(records[0]["filename"], "clip.mp4")
        self.assertEqual(records[0]["video_path"], "Videos/clip.mp4")
        self.assertEqual(VideoLibrary(self.root).status(), {"count": 1, "described": 1})

    def test_source_title_caption_and_settings_invalidate_cache(self):
        self.assertTrue(pipeline.cached(self.root, self.record, "text", self.config))
        self.assertFalse(pipeline.cached(self.root, dict(self.record, source_sha256="changed"), "video", self.config))
        self.assertFalse(pipeline.cached(self.root, dict(self.record, title="New title"), "text", self.config))
        different = dict(self.config, spec=dict(self.config["spec"], chunk_seconds=4))
        self.assertFalse(pipeline.cached(self.root, self.record, "video", different))
        (self.root / "videodesc/clip.txt").write_text("Edited description")
        self.assertFalse(pipeline.cached(self.root, self.record, "text", self.config))

    def test_stale_video_and_title_not_indexed(self):
        self.assertIsNotNone(CompositeLibrary(self.root).all()[0]["vector"])
        self.video.write_bytes(b"changed video")
        record = CompositeLibrary(self.root).all()[0]
        self.assertIsNone(record["vector"])
        self.assertFalse(record["components_ready"])
        self.assertTrue(record["error"])

    def test_mixed_component_revisions_rejected(self):
        path = self.root / "embs/audio_clip.pth"
        payload = torch.load(path, weights_only=True)
        payload["revision"] = "different"
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "revision"):
            make_vca_vector("clip", self.root / "embs")

    def test_corrupt_or_unprovenanced_fusion_rejected(self):
        path = self.root / "vcavectors/vca_with_text_clip.npy"
        np.save(path, np.ones(6144, np.float32))
        with self.assertRaises(ValueError):
            load_fused_vector(path)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            pipeline.validate_all(self.root, [self.record], self.config)
        for dimension in (1408, 164224):
            np.save(path, np.ones(dimension, np.float32))
            with self.assertRaisesRegex(ValueError, "6144-D"):
                load_fused_vector(path)

    def test_active_cli_and_notebook_are_omni(self):
        project = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(project / "generate_all_vectors.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--chunk-seconds", result.stdout)
        notebook = json.loads((project / "Run_All_Vectors_Colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile(cell["source"], "<colab-cell>", "exec")

    def test_resume_does_not_load_model_when_all_outputs_valid(self):
        with patch("omni_features.OmniEncoder") as model, contextlib.redirect_stdout(io.StringIO()):
            pipeline.encode_records([self.record], self.root, self.root, self.config, "cpu")
        model.assert_not_called()

    def test_text_pooling_covers_all_chunks_and_skips_logits(self):
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(1, 8))}
        class Decoder:
            def __call__(self, input_ids, attention_mask, **kwargs):
                values = input_ids.float().unsqueeze(-1).repeat(1, 1, 2048)
                values[:, :, 1] = 1
                return SimpleNamespace(last_hidden_state=values)
        result = pool_text("all chunks", Tokenizer(), Decoder(), "cpu", chunk_tokens=3)
        expected = torch.ones(2048) * 4
        expected[1] = 1
        torch.testing.assert_close(result, expected / expected.norm())

    def test_real_media_segments_cover_whole_clip_and_corrupt_cache_rebuilds(self):
        import imageio_ffmpeg
        path = self.root / "actual.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
                        "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=8",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
                        "-t", "3.2", "-c:v", "libx264", "-c:a", "aac", str(path)], check=True)
        record = dict(stem=path.stem, relative_path=str(path), title="Test clip", source_sha256=pipeline.digest_file(path))
        spec = dict(self.config["spec"], chunk_seconds=1.5)
        result = pipeline.decode_media(self.root, record, spec)
        segments = result["segments"]
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0]["start"], 0)
        self.assertAlmostEqual(segments[-1]["end"], result["duration_seconds"])
        self.assertTrue(all(row["duration"] <= 1.5 for row in segments))
        for left, right in zip(segments, segments[1:]):
            self.assertEqual(left["end"], right["start"])
        directory = pipeline.media_directory(self.root, record, spec)
        for row in segments:
            frames, audio = pipeline.read_segment(directory / row["file"], spec)
            self.assertEqual(frames.shape, (4, 224, 224, 3))
            self.assertGreater(len(audio), 1000)
        (directory / segments[0]["file"]).write_bytes(b"corrupt")
        rebuilt = pipeline.decode_media(self.root, record, spec)
        self.assertEqual(rebuilt, result)

    def test_encode_records_uses_native_features_and_audiovisual_description(self):
        other = self.root / "output"
        cfg = config()
        directory = pipeline.media_directory(self.root, self.record, cfg["spec"])
        directory.mkdir(parents=True)
        np.savez_compressed(directory / "segment.npz", frames=np.zeros((4,224,224,3), np.uint8), audio=np.ones(16000, np.float32)*.1)
        metadata = dict(segments=[dict(file="segment.npz", start=0., end=1., duration=1.)])
        with patch("omni_features.OmniEncoder") as constructor, patch.object(pipeline, "decode_media", return_value=metadata):
            encoder = constructor.return_value
            encoder.revision = cfg["revision"]
            encoder.encode_segment.return_value = dict(video=torch.ones(2048), audio=torch.arange(1,2049).float(), description="Water is poured; splashing is audible.")
            encoder.encode_text.return_value = torch.ones(2048)
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.encode_records([self.record], self.root, other, cfg, "cpu")
            self.assertEqual(encoder.encode_segment.call_count, 1)
            text = encoder.encode_text.call_args.args[0]
            self.assertIn("splashing is audible", text)
            self.assertIn("Title: Pouring water", text)
        self.assertTrue(all(pipeline.cached(other, self.record, kind, cfg) for kind in pipeline.MODELS))
        pipeline.fuse_record(other, self.record)
        self.assertEqual(load_records(other / "embs")[0]["embedding"].shape, (2048,))

    def test_prepare_segment_passes_real_audio_and_correct_timing(self):
        encoder = OmniEncoder.__new__(OmniEncoder)
        encoder.device, encoder.dtype = "cpu", torch.float32
        encoder.processor = unittest.mock.Mock()
        encoder.processor.apply_chat_template.return_value = "prompt"
        encoder.processor.feature_extractor.hop_length = 160
        encoder.processor.return_value = {"input_ids": torch.ones((1, 2), dtype=torch.long)}
        frames = np.zeros((4, 224, 224, 3), np.uint8)
        audio = np.zeros(128000, np.float32)
        encoder.prepare_segment(frames, audio, 8, self.config["spec"])
        kwargs = encoder.processor.call_args.kwargs
        self.assertTrue(kwargs["videos_kwargs"]["use_audio_in_video"])
        self.assertIs(kwargs["audio"][0], audio)
        self.assertEqual(kwargs["audio_kwargs"]["max_length"], len(audio))
        self.assertEqual(kwargs["videos_kwargs"]["fps"], 0.5)
        self.assertFalse(kwargs["videos_kwargs"]["do_sample_frames"])
        self.assertFalse(kwargs["videos_kwargs"]["do_resize"])

    def test_actual_audio_preprocessing_handles_partial_final_hop(self):
        from transformers import WhisperFeatureExtractor
        extractor = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, chunk_length=300)
        audio = np.zeros(16007, np.float32)
        padded = ((len(audio) + extractor.hop_length - 1) // extractor.hop_length) * extractor.hop_length
        result = extractor([audio], sampling_rate=16000, padding="max_length", max_length=padded,
                           truncation=False, return_attention_mask=True, return_tensors="pt")
        self.assertEqual(result["input_features"].shape[-1], result["attention_mask"].shape[-1])
        self.assertEqual(result["input_features"].shape[-1], 101)

    def test_real_tiny_thinker_loads_prefix_and_encodes_audio_video_text(self):
        from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniThinkerForConditionalGeneration
        cfg = Qwen2_5OmniConfig(thinker_config=dict(
            text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1,
                             rope_scaling=dict(type="default", mrope_section=[1, 1, 2])),
            audio_config=dict(d_model=16, encoder_attention_heads=2, encoder_ffn_dim=32,
                              encoder_layers=1, output_dim=16, num_mel_bins=4),
            vision_config=dict(depth=1, embed_dim=16, hidden_size=16, num_heads=2, intermediate_size=32,
                               out_hidden_size=16, patch_size=2, spatial_merge_size=1,
                               temporal_patch_size=2, fullatt_block_indexes=[0])),
            enable_audio_output=False)
        full = Qwen2_5OmniForConditionalGeneration(cfg).eval()
        directory = self.root / "tiny_model"
        full.save_pretrained(directory)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(directory, config=cfg.thinker_config).eval()
        torch.testing.assert_close(full.thinker.model.embed_tokens.weight, model.model.embed_tokens.weight)
        self.assertFalse(hasattr(model, "talker"))
        with torch.inference_mode():
            visual = model.get_video_features(torch.randn(8, 24), torch.tensor([[2, 2, 2]]))
            audio = model.get_audio_features(torch.randn(1, 4, 100), torch.ones(1, 100, dtype=torch.long))
            text = model.model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False).last_hidden_state
        self.assertEqual(visual.shape[-1], 16)
        self.assertEqual(audio.shape[-1], 16)
        self.assertEqual(text.shape, (1, 3, 16))
        self.assertTrue(torch.isfinite(audio).all())
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerTextModel
        decoder = Qwen2_5OmniThinkerTextModel.from_pretrained(
            directory, config=cfg.thinker_config.text_config,
            key_mapping={r"^thinker\.model\.": ""}, torch_dtype=torch.bfloat16,
            device_map={"": "cpu"},
        ).eval()
        reference = full.thinker.model.to(torch.bfloat16)
        for name, value in decoder.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
        with torch.inference_mode():
            ids = torch.tensor([[1, 2, 3]])
            torch.testing.assert_close(
                decoder(input_ids=ids, use_cache=False).last_hidden_state,
                reference(input_ids=ids, use_cache=False).last_hidden_state,
                rtol=0, atol=0,
            )


if __name__ == "__main__":
    unittest.main()
