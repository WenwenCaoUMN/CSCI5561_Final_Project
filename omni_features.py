"""Native Qwen2.5-Omni encoders, audiovisual captions, and text hidden states."""

from feature_schema import DEFAULT_SPEC, DIMENSIONS, MODEL_ID, unit_vector

SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                 "capable of perceiving auditory and visual inputs, as well as generating text and speech.")


def pool_text(text, tokenizer, text_model, device, chunk_tokens=512):
    """Pool only the final decoder layer, without allocating vocabulary logits/all layers."""
    import torch
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("Cannot embed empty text.")
    total, count = None, 0
    with torch.inference_mode():
        for start in range(0, len(ids), chunk_tokens):
            tokens = torch.tensor([ids[start:start + chunk_tokens]], device=device)
            mask = torch.ones_like(tokens)
            states = text_model(input_ids=tokens, attention_mask=mask, use_cache=False,
                                return_dict=True).last_hidden_state
            partial = states[0].float().sum(dim=0).cpu()
            total = partial if total is None else total + partial
            count += tokens.shape[1]
    return unit_vector(total / count, DIMENSIONS["text"])


class OmniTextEncoder:
    """Load only the original Omni text decoder for semantic text queries."""

    def __init__(self, revision=None, device="cpu"):
        import torch
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerTextModel
        config = AutoConfig.from_pretrained(MODEL_ID, revision=revision)
        self.revision = config._commit_hash
        if not self.revision:
            raise ValueError("Cannot determine the model checkpoint commit.")
        from pathlib import Path
        from transformers.utils.hub import cached_file
        tokenizer_config = cached_file(MODEL_ID, "tokenizer_config.json", revision=self.revision)
        for filename in ("tokenizer.json", "vocab.json", "merges.txt"):
            cached_file(MODEL_ID, filename, revision=self.revision)
        self.tokenizer = AutoTokenizer.from_pretrained(str(Path(tokenizer_config).parent), local_files_only=True)
        import json
        snapshot = Path(tokenizer_config).parent
        index_path = snapshot / "model.safetensors.index.json"
        complete = index_path.is_file() and all(
            (snapshot / name).is_file()
            for name in set(json.loads(index_path.read_text())["weight_map"].values())
        )
        # BF16 preserves the indexed model's precision and bounds CPU memory.
        self.model = Qwen2_5OmniThinkerTextModel.from_pretrained(
            str(snapshot) if complete else MODEL_ID, config=config.thinker_config.text_config,
            revision=self.revision, local_files_only=complete,
            key_mapping={r"^thinker\.model\.": ""}, torch_dtype=torch.bfloat16,
            device_map={"": device}, attn_implementation="sdpa",
        ).eval()
        self.device = device

    def encode_text(self, text):
        return pool_text(text, self.tokenizer, self.model, self.device,
                         DEFAULT_SPEC["text_chunk_tokens"])


class OmniEncoder:
    def __init__(self, revision=None, device="cuda", attention="sdpa"):
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        config = AutoConfig.from_pretrained(MODEL_ID, revision=revision)
        # Do not construct or load Talker/Token2Wav at all. Audio INPUT stays enabled.
        self.revision = config._commit_hash
        if not self.revision:
            raise ValueError("Cannot determine the model checkpoint commit.")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        # The class has base_model_prefix='thinker': HF strips that prefix from
        # the full checkpoint and ignores speech-output weights.
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            MODEL_ID, config=config.thinker_config, revision=self.revision, torch_dtype=dtype,
            device_map={"": device}, attn_implementation=attention,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, revision=self.revision)
        self.device, self.dtype = device, dtype
        if self.model.config.text_config.hidden_size != DIMENSIONS["text"]:
            raise ValueError("Unexpected Omni text hidden dimension.")

    def prepare_segment(self, frames, audio, duration, spec):
        import torch
        messages = [dict(role="system", content=[dict(type="text", text=SYSTEM_PROMPT)]),
                    dict(role="user", content=[dict(type="video", video="sampled-segment"),
                                               dict(type="text", text=spec["caption_prompt"])])]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Align dynamic audio padding to the Whisper hop length. Otherwise a
        # partial final hop can make the feature mask longer than the mel tensor.
        hop = self.processor.feature_extractor.hop_length
        padded_samples = ((len(audio) + hop - 1) // hop) * hop
        inputs = self.processor(
            text=prompt, videos=[frames], audio=[audio], return_tensors="pt",
            use_audio_in_video=True,
            videos_kwargs=dict(fps=len(frames) / duration, do_sample_frames=False, do_resize=False),
            audio_kwargs=dict(sampling_rate=spec["audio_sampling_rate"], max_length=padded_samples,
                              truncation=False, return_attention_mask=True),
        )
        return {key: value.to(device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype)
                if torch.is_tensor(value) else value for key, value in inputs.items()}

    def encode_segment(self, frames, audio, duration, spec, want_video=True, want_audio=True, want_caption=True):
        import torch
        inputs = self.prepare_segment(frames, audio, duration, spec)
        result = {}
        with torch.inference_mode():
            if want_video:
                states = self.model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
                result["video"] = states.float().mean(dim=0).cpu()
            if want_audio:
                states = self.model.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"])
                result["audio"] = states.float().mean(dim=0).cpu()
            if want_caption:
                # The Thinker directly returns text token IDs, with no speech synthesis.
                self.model.rope_deltas = None
                ids = self.model.generate(**inputs, use_audio_in_video=True, do_sample=False,
                                          max_new_tokens=spec["caption_max_new_tokens"])
                description = self.processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:],
                                                           skip_special_tokens=True)[0].strip()
                if not description:
                    raise ValueError("Omni returned an empty audiovisual description.")
                result["description"] = description
        return result

    def encode_text(self, text):
        return pool_text(text, self.processor.tokenizer, self.model.model, self.device,
                         DEFAULT_SPEC["text_chunk_tokens"])
