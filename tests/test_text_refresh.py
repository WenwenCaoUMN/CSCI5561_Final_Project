import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch

from caption_policy import single_paragraph, summary_groups, validate_paragraph
from feature_schema import digest_file
from import_text_refresh import import_results
from omni_fixtures import write_outputs
from omni_pipeline import atomic_json
from refresh_text_features import prepare_run, refresh
from text_refresh_common import export_results, record_paths, validate_dataset


class FakeEncoder:
    def __init__(self, revision, *args, **kwargs):
        self.revision = revision
        self.encoded_texts = []

    def encode_segment(self, *args, **kwargs):
        assert kwargs == dict(want_video=False, want_audio=False, want_caption=True)
        return dict(description="Water is poured.\nHuman: An unrelated question?",
                    caption_generation=dict(attempts=[dict(raw_output="Water is poured.",
                        input_video_tokens=128, input_audio_tokens=174)]))

    def summarize_captions(self, captions):
        assert captions == ["Water is poured.", "Water is poured."]
        return "Water is poured into a glass.", dict(method="qwen_caption_reduction", generations=[])

    def encode_text(self, text):
        self.encoded_texts.append(text)
        assert "Human:" not in text and "?" not in text
        v = torch.arange(1, 2049).float()
        return v / v.norm()


class TextRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)/"project"
        folder = self.project/"Videos"/"01 Action"
        folder.mkdir(parents=True)
        titles = dict(a="Pouring water", b="Typing keyboard")
        (self.project/"video_titles.json").write_text(json.dumps(titles), encoding="utf-8")
        for stem, title in titles.items():
            video = folder/f"{stem}.mp4"
            video.write_bytes(("video-"+stem).encode())
            write_outputs(self.project, video, title, "Old caption. Human: Dialogue continuation.")
        self.output = Path(self.temp.name)/"refreshed"
        self.run = prepare_run(self.project, self.output)
        self.metadata = dict(segments=[dict(file="0.npz",start=0.,end=4.,duration=4.),
                                       dict(file="1.npz",start=4.,end=8.,duration=4.)])

    def generate(self, factory=None, limit=None):
        factory = factory or Mock(side_effect=FakeEncoder)
        with patch("refresh_text_features.decode_media", return_value=self.metadata), \
             patch("refresh_text_features.read_segment", return_value=(np.zeros((4,224,224,3)),np.zeros(64000))):
            return refresh(self.project, self.output, self.run, limit=limit, device="cpu", encoder_factory=factory)

    def archive(self):
        self.generate()
        target = Path(self.temp.name)/"results.zip"
        export_results(self.output, target)
        return target

    def snapshot(self):
        return {name:digest_file(self.project/name) for r in self.run["inputs"]["videos"] for name in record_paths(r["stem"])}

    def test_clean_before_encoding_and_preserve_native_inputs(self):
        factory = Mock(side_effect=FakeEncoder)
        report = self.generate(factory)
        self.assertEqual((report["passed"],report["failed"]), (2,0))
        for record in self.run["inputs"]["videos"]:
            stem = record["stem"]
            payload = torch.load(self.output/"embs"/f"text_{stem}.pth",weights_only=True)
            self.assertEqual(payload["text"], f"Title: {record['title']}\nDescription: Water is poured into a glass.")
            self.assertNotIn("\n",payload["description"])
            for kind,checksum in record["native_sha256"].items():
                self.assertEqual(digest_file(self.output/"embs"/f"{kind}_{stem}.pth"),checksum)

    def test_resume_skips_valid_outputs_and_repairs_incomplete_record(self):
        self.generate(limit=1)
        factory = Mock(side_effect=FakeEncoder)
        self.assertEqual(self.generate(factory)["passed"],2)
        self.assertEqual(factory.call_count,1)
        factory.reset_mock()
        self.generate(factory)
        factory.assert_not_called()
        (self.output/"videodesc/a.txt").write_text("An edited caption?",encoding="utf-8")
        self.generate(factory)
        self.assertEqual(factory.call_count,1)

    def test_changed_titles_refuse_reuse_of_output_directory(self):
        titles=json.loads((self.project/"video_titles.json").read_text())
        titles["a"]="Changed title"
        (self.project/"video_titles.json").write_text(json.dumps(titles))
        with self.assertRaisesRegex(ValueError,"changed"):
            prepare_run(self.project,self.output)

    def test_export_rejects_partial_dataset(self):
        self.generate(limit=1)
        with self.assertRaisesRegex(ValueError,"complete dataset"):
            export_results(self.output,Path(self.temp.name)/"partial.zip")

    def test_import_dry_run_then_apply_without_model_loading(self):
        archive=self.archive()
        old=self.snapshot()
        with patch("omni_features.OmniEncoder",side_effect=AssertionError("Do not load a model")):
            audit=import_results(archive,self.project,dry_run=True)
            self.assertFalse(audit["applied"])
            self.assertEqual(old,self.snapshot())
            audit=import_results(archive,self.project)
        self.assertTrue(audit["applied"])
        self.assertTrue((Path(audit["backup"])/"embs/text_a.pth").is_file())
        from search_window import VideoLibrary
        from video_similarity import CompositeLibrary
        self.assertEqual(VideoLibrary(self.project).status(),dict(count=2,described=2))
        self.assertTrue(all(r["vector"] is not None for r in CompositeLibrary(self.project).all()))
        self.assertEqual(import_results(archive,self.project)["changed_files"],[])

    def test_tampered_zip_rejected_before_replacing_any_local_feature(self):
        archive=self.archive()
        broken=Path(self.temp.name)/"tampered.zip"
        with zipfile.ZipFile(archive) as source,zipfile.ZipFile(broken,"w") as dest:
            for name in source.namelist():
                dest.writestr(name,b"Changed data" if name=="videodesc/a.txt" else source.read(name))
        old=self.snapshot()
        with self.assertRaisesRegex(ValueError,"checksum"):
            import_results(broken,self.project)
        self.assertEqual(old,self.snapshot())

    def test_native_feature_mismatch_rejected(self):
        archive=self.archive()
        path=self.project/"embs/video_a.pth"
        payload=torch.load(path,weights_only=True)
        v=torch.zeros(2048);v[0]=1
        torch.save(dict(payload,embedding=v),path)
        old=self.snapshot()
        with self.assertRaisesRegex(ValueError,"differ"):
            import_results(archive,self.project)
        self.assertEqual(old,self.snapshot())

    def test_unexpected_native_file_and_path_traversal_rejected(self):
        archive=self.archive()
        for name in ("embs/video_a.pth","../escape.txt"):
            broken=Path(self.temp.name)/"unsafe.zip"
            with zipfile.ZipFile(archive) as source,zipfile.ZipFile(broken,"w") as dest:
                for member in source.namelist(): dest.writestr(member,source.read(member))
                dest.writestr(name,b"bad")
            with self.assertRaises(ValueError): import_results(broken,self.project)

    def test_failed_replace_rolls_back_preceding_updates(self):
        archive=self.archive()
        old=self.snapshot()
        original_replace=Path.replace
        def fail_at_b(path,target):
            if path.name=="text_b.pth.text_refresh.tmp": raise PermissionError("Simulated locked file")
            return original_replace(path,target)
        with patch.object(Path,"replace",fail_at_b):
            with self.assertRaises(PermissionError): import_results(archive,self.project)
        self.assertEqual(old,self.snapshot())

    def test_summary_groups_preserve_later_segments_and_bound_inputs(self):
        tokenizer=lambda text,**kwargs:dict(input_ids=list(range(len(text.split()))))
        captions=[f"Segment {i} shows an action." for i in range(20)]
        groups=summary_groups(captions,tokenizer,budget=30)
        self.assertEqual([text for group in groups for text in group],captions)
        self.assertTrue(all(sum(len(text.split())+8 for text in group)<=30 for group in groups))

    def test_caption_policy_cleans_roles_and_rejects_contaminated_prose(self):
        self.assertEqual(single_paragraph("A hand moves. Human: What next?"),"A hand moves.")
        self.assertEqual(single_paragraph("A hand moves.\n\nPaper bends."),"A hand moves. Paper bends.")
        for invalid in ("Human: Hello","Paper moves?","Paper. \u5916\u5f62", "Feel free to ask.","- A hand moves."):
            with self.assertRaises(ValueError): single_paragraph(invalid)
        with self.assertRaises(ValueError): validate_paragraph("Two\nparagraphs.")


if __name__=="__main__": unittest.main()
