import unittest
from unittest.mock import Mock
import numpy as np
import torch

from omni_features import CAPTION_POLICY_ID, CAPTION_STOP_STRINGS, OmniEncoder, caption_text


class CaptionGenerationTests(unittest.TestCase):
    def test_summary_uses_omni_structured_content_and_same_decoder(self):
        from transformers import BatchEncoding
        encoder = OmniEncoder.__new__(OmniEncoder)
        encoder.device = "cpu"
        encoder.processor = Mock()
        tokenizer = encoder.processor.tokenizer
        tokenizer.eos_token_id, tokenizer.pad_token_id = 151645,151643
        tokenizer.convert_tokens_to_ids.side_effect = lambda text: {"<|im_end|>":151645,"<|endoftext|>":151643}[text]
        def tokenize(text, **kwargs):
            if kwargs.get("return_tensors"):
                return BatchEncoding(dict(input_ids=torch.tensor([[1,2]]),attention_mask=torch.ones((1,2),dtype=torch.long)))
            return dict(input_ids=[0]*len(text.split()))
        tokenizer.side_effect = tokenize
        def template(messages, **kwargs):
            self.assertTrue(all(isinstance(m["content"],list) for m in messages))
            self.assertTrue(all(m["content"][0]["type"]=="text" for m in messages))
            return "Prompt"
        encoder.processor.apply_chat_template.side_effect = template
        encoder.processor.batch_decode.return_value = ["Water is poured into a glass."]
        encoder.model = Mock()
        encoder.model.generate.return_value = torch.tensor([[1,2,7,151645]])
        result,audit = encoder.summarize_captions(["Water is poured.","A glass is filled."])
        self.assertEqual(result,"Water is poured into a glass.")
        self.assertEqual(audit["levels"],1)
        self.assertEqual(audit["generations"][0]["input_captions"],["Water is poured.","A glass is filled."])
        self.assertEqual(encoder.model.generate.call_count,1)

    def test_role_continuation_is_a_boundary_not_caption_content(self):
        self.assertEqual(caption_text("Paper is squeezed.\nHuman: What happens next?"), "Paper is squeezed.")
        self.assertEqual(caption_text("Paper is squeezed.\nHuman"), "Paper is squeezed.")
        self.assertEqual(caption_text("Paper is squeezed.<|im_start|>user"), "Paper is squeezed.")

    def test_invalid_outputs_are_rejected(self):
        for text in ("", "Human: Hello", "A paper. \u5916\u5f62\u7279\u5f81", "What is happening?"):
            with self.assertRaises(ValueError):
                caption_text(text)

    def test_generation_uses_turn_stops_and_records_raw_model_output(self):
        encoder = OmniEncoder.__new__(OmniEncoder)
        encoder.processor = Mock()
        tokenizer = encoder.processor.tokenizer
        tokenizer.eos_token_id = 151645
        tokenizer.pad_token_id = 151643
        tokenizer.video_token_id = 151656
        tokenizer.audio_token_id = 151646
        tokenizer.convert_tokens_to_ids.side_effect = lambda value: {"<|im_end|>":151645,"<|endoftext|>":151643}[value]
        encoder.prepare_segment = Mock(return_value={"input_ids":torch.tensor([[1,2,151656,151646]])})
        encoder.model = Mock()
        encoder.model.generate.return_value = torch.tensor([[1,2,151656,151646,3,4,5]])
        encoder.processor.batch_decode.return_value = ["A hand crumples paper.\nHuman: More dialogue"]
        text, audit = encoder.generate_caption(np.zeros((4,224,224,3)), np.zeros(16000), 1, dict(caption_prompt="Describe.",caption_max_new_tokens=96))
        self.assertEqual(text, "A hand crumples paper.")
        kwargs = encoder.model.generate.call_args.kwargs
        self.assertEqual(kwargs["eos_token_id"], [151643,151645])
        self.assertEqual(kwargs["stop_strings"], CAPTION_STOP_STRINGS)
        self.assertIs(kwargs["tokenizer"], tokenizer)
        self.assertEqual(audit["policy_id"], CAPTION_POLICY_ID)
        self.assertEqual(audit["attempts"][0]["input_audio_tokens"], 1)
        self.assertIn("Human:", audit["attempts"][0]["raw_output"])


if __name__ == "__main__":
    unittest.main()
