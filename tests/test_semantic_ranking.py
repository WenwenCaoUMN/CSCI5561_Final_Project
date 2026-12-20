import unittest
from unittest.mock import patch

import torch

from semantic_ranking import HybridTextIndex, clean_description
from search_videos import search


def record(stem, title, description, vector):
    return dict(filename=stem + ".mp4", video_path="Videos/Action/" + stem + ".mp4",
                title=title, description=description, embedding=torch.tensor(vector, dtype=torch.float32),
                model="fixture", revision="same-revision", feature_signature="fixture-signature")


class SemanticRankingTests(unittest.TestCase):
    def test_lexical_evidence_corrects_semantic_hub_without_query_aliases(self):
        records = [record("desk", "Desk", "A desk is visible.", [1, 0]),
                   record("typing", "Typing", "Hands are typing on a keyboard.", [0.8, 0.6])]
        with patch("search_videos.encode_text", return_value=torch.tensor([1., 0.])) as encoder:
            baseline = search("keyboard", records, mode="semantic_raw")
            fixed = search("keyboard", records, mode="semantic")
        self.assertEqual(baseline[0]["filename"], "desk.mp4")
        self.assertEqual(fixed[0]["filename"], "typing.mp4")
        self.assertEqual(fixed[0]["retrieval_method"], "hybrid")
        self.assertGreater(fixed[0]["lexical_score"], 0)
        self.assertEqual(encoder.call_count, 2)
        self.assertEqual(encoder.call_args.kwargs["revision"], "same-revision")

    def test_variants_ranked_independently_even_when_input_is_shuffled(self):
        original = record("sample", "Sample", "A keyboard.", [1, 0])
        variants = [record("sample" + suffix, "Sample", "A keyboard.", [1, 0])
                    for suffix in ("_aud_d", "_vis_d", "_vis_aud_d")]
        other = record("other", "Other", "A book.", [0, 1])
        index = HybridTextIndex(variants + [other, original])
        results = index.rank("keyboard", torch.tensor([1., 0.]), 5)
        self.assertEqual(len(results), 5)
        self.assertEqual({r["filename"] for r in results},
                         {r["filename"] for r in variants + [other, original]})
        self.assertEqual({r["filename"] for r in results[:4]},
                         {r["filename"] for r in variants + [original]})
        self.assertTrue(torch.equal(original["embedding"], torch.tensor([1., 0.])))

    def test_no_word_overlap_retains_vector_based_search(self):
        records = [record("a", "First", "An apple.", [1, 0]),
                   record("b", "Second", "A book.", [0, 1])]
        result = HybridTextIndex(records).rank("unseenword", torch.tensor([0., 1.]), 2)
        self.assertEqual(result[0]["filename"], "b.mp4")
        self.assertTrue(all(r["lexical_score"] == 0 for r in result))
        self.assertGreater(result[0]["semantic_score"], result[1]["semantic_score"])

    def test_dialogue_removed_per_segment_without_losing_later_captions(self):
        description = ("[0.00-4.00s] A kettle pours water. Human: A distracting keyboard. "
                       "[4.00-8.00s] A glass is filled. Assistant: More unrelated material.")
        cleaned = clean_description(description)
        self.assertIn("kettle pours water", cleaned)
        self.assertIn("glass is filled", cleaned)
        self.assertNotIn("keyboard", cleaned)
        self.assertNotIn("Human:", cleaned)

    def test_variant_uses_its_own_vector_title_and_description(self):
        original = record("sample", "Book", "A desk.", [0, 1])
        degraded = record("sample_aud_d", "Keyboard", "Hands typing.", [2, 0])
        with patch("search_videos.encode_text", return_value=torch.tensor([1., 0.])):
            for query in ("keyboard", "typing"):
                with self.subTest(query=query):
                    results = search(query, [original, degraded], mode="semantic")
                    self.assertEqual([r["filename"] for r in results],
                                     ["sample_aud_d.mp4", "sample.mp4"])
                    self.assertAlmostEqual(results[0]["semantic_score"], 1.0)
                    self.assertAlmostEqual(results[1]["semantic_score"], 0.0)
                    self.assertGreater(results[0]["lexical_score"], 0)
                    self.assertEqual(results[1]["lexical_score"], 0)
        self.assertTrue(torch.equal(degraded["embedding"], torch.tensor([2., 0.])))


if __name__ == "__main__":
    unittest.main()
