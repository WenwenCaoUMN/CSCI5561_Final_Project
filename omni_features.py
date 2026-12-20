"""Native Qwen2.5-Omni encoders, audiovisual captions, and text hidden states."""

from feature_schema import DEFAULT_SPEC, DIMENSIONS, MODEL_ID, unit_vector

SYSTEM_PROMPT = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
                 "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
CAPTION_POLICY_ID = "qwen25omni_single_turn_english_v2"
CAPTION_CONSTRAINT = (" Return only one concise English caption of this segment. "
                      "Do not ask questions, offer help, invent a conversation, or add speaker labels. "
                      "If something cannot be identified, state the uncertainty briefly. "
                      "End your answer after the caption.")
CAPTION_STOP_STRINGS = ["\nHuman", "\nUser:", "\nAssistant:", "\n### Human", "<|im_start|>"]


def caption_text(raw):
    """Keep model text before any continued dialogue; never author replacement prose."""
    from caption_policy import single_paragraph
    return single_paragraph(raw)


def caption_eos_ids(tokenizer):
    ids = sorted({value for value in [tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]
        if isinstance(value, int) and value >= 0})
    if not ids:
        raise ValueError("Cannot determine Omni end-of-turn token IDs.")
    return ids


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
    def __init__(self, revision=None, device="cuda", attention="sdpa", precision=None):
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        config = AutoConfig.from_pretrained(MODEL_ID, revision=revision)
        # Do not construct or load Talker/Token2Wav at all. Audio INPUT stays enabled.
        self.revision = config._commit_hash
        if not self.revision:
            raise ValueError("Cannot determine the model checkpoint commit.")
        if precision not in (None, "bfloat16", "float32"):
            raise ValueError("Precision must be bfloat16 or float32.")
        dtype = torch.bfloat16 if precision == "bfloat16" or (precision is None and device == "cuda") else torch.float32
        # The class has base_model_prefix='thinker': HF strips that prefix from
        # the full checkpoint and ignores speech-output weights.
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            MODEL_ID, config=config.thinker_config, revision=self.revision, torch_dtype=dtype,
            device_map={"": device}, attn_implementation=attention,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, revision=self.revision, use_fast=False)
        self.device, self.dtype = device, dtype
        if self.model.config.text_config.hidden_size != DIMENSIONS["text"]:
            raise ValueError("Unexpected Omni text hidden dimension.")

    def prepare_segment(self, frames, audio, duration, spec, caption_prompt=None):
        import torch
        messages = [dict(role="system", content=[dict(type="text", text=SYSTEM_PROMPT)]),
                    dict(role="user", content=[dict(type="video", video="sampled-segment"),
                                               dict(type="text", text=caption_prompt or spec["caption_prompt"])])]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Align dynamic audio padding to the Whisper hop length. Otherwise a
        # partial final hop can make the feature mask longer than the mel tensor.
        hop = self.processor.feature_extractor.hop_length
        padded_samples = ((len(audio) + hop - 1) // hop) * hop
        inputs = self.processor(
            text=prompt, videos=[frames], audio=[audio], return_tensors="pt",
            videos_kwargs=dict(fps=len(frames) / duration, do_sample_frames=False, do_resize=False,
                               use_audio_in_video=True),
            audio_kwargs=dict(sampling_rate=spec["audio_sampling_rate"], max_length=padded_samples,
                              truncation=False, return_attention_mask=True),
        )
        return {key: value.to(device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype)
                if torch.is_tensor(value) else value for key, value in inputs.items()}

    def encode_segment(self, frames, audio, duration, spec, want_video=True, want_audio=True, want_caption=True):
        import torch
        inputs = self.prepare_segment(frames, audio, duration, spec) if want_video or want_audio else None
        result = {}
        with torch.inference_mode():
            if want_video:
                states = self.model.get_video_features(inputs["pixel_values_videos"], inputs["video_grid_thw"])
                result["video"] = states.float().mean(dim=0).cpu()
            if want_audio:
                states = self.model.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"])
                result["audio"] = states.float().mean(dim=0).cpu()
            if want_caption:
                result["description"], result["caption_generation"] = self.generate_caption(frames, audio, duration, spec)
        return result

    def generate_caption(self, frames, audio, duration, spec):
        """Generate a single model-authored turn with explicit end/role boundaries."""
        import torch
        tokenizer = self.processor.tokenizer
        eos_ids = caption_eos_ids(tokenizer)
        attempts = []
        for attempt in range(2):
            prompt = spec["caption_prompt"] + CAPTION_CONSTRAINT
            if attempt:
                prompt += " English only. Write a factual caption, not a question or dialogue."
            inputs = self.prepare_segment(frames, audio, duration, spec, caption_prompt=prompt)
            input_ids = inputs["input_ids"]
            video_tokens = int((input_ids == tokenizer.video_token_id).sum())
            audio_tokens = int((input_ids == tokenizer.audio_token_id).sum())
            if video_tokens <= 0 or audio_tokens <= 0:
                raise ValueError("Audiovisual captions require both video and audio placeholder tokens.")
            self.model.rope_deltas = None
            with torch.inference_mode():
                ids = self.model.generate(**inputs, use_audio_in_video=True, do_sample=False,
                    max_new_tokens=spec["caption_max_new_tokens"], eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id, stop_strings=CAPTION_STOP_STRINGS, tokenizer=tokenizer)
            generated = ids[:, inputs["input_ids"].shape[1]:]
            raw = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            audit = dict(policy_id=CAPTION_POLICY_ID, prompt=prompt, raw_output=raw,
                         generated_token_ids=generated[0].detach().cpu().tolist(),
                         eos_token_ids=eos_ids, stop_strings=CAPTION_STOP_STRINGS,
                         max_new_tokens=spec["caption_max_new_tokens"], attempt=attempt+1)
            audit.update(input_video_tokens=video_tokens, input_audio_tokens=audio_tokens)
            attempts.append(audit)
            try:
                return caption_text(raw), dict(policy_id=CAPTION_POLICY_ID, attempts=attempts)
            except ValueError as exc:
                audit["rejected_reason"] = str(exc)
        raise ValueError("Omni did not produce a valid single-turn English caption after two attempts.")

    def summarize_captions(self, captions):
        """Reduce chronological model captions using the same Qwen decoder."""
        import torch
        from caption_policy import (SUMMARY_PROMPT, SUMMARY_MAX_NEW_TOKENS,
                                    single_paragraph, summary_groups)
        current = [single_paragraph(text) for text in captions]
        if not current:
            raise ValueError("Cannot summarize an empty video.")
        audits, level = [], 0
        tokenizer = self.processor.tokenizer
        while len(current) > 1:
            reduced = []
            for group in summary_groups(current, tokenizer):
                if len(group) == 1:
                    reduced.append(group[0])
                    continue
                last_error = None
                for attempt in range(2):
                    instruction = SUMMARY_PROMPT + "\n".join(f"{i+1}. {text}" for i,text in enumerate(group))
                    if attempt:
                        instruction += "\nEnglish only. Return one factual paragraph without questions or dialogue."
                    messages = [dict(role="system", content=[dict(type="text", text=SYSTEM_PROMPT)]),
                                dict(role="user", content=[dict(type="text", text=instruction)])]
                    prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
                    self.model.rope_deltas = None
                    with torch.inference_mode():
                        ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=SUMMARY_MAX_NEW_TOKENS,
                            eos_token_id=caption_eos_ids(tokenizer), pad_token_id=tokenizer.pad_token_id,
                            stop_strings=CAPTION_STOP_STRINGS, tokenizer=tokenizer)
                    generated = ids[:, inputs["input_ids"].shape[1]:]
                    raw = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
                    audit = dict(level=level, attempt=attempt+1, input_captions=group, prompt=instruction,
                                 raw_output=raw, generated_token_ids=generated[0].detach().cpu().tolist(),
                                 max_new_tokens=SUMMARY_MAX_NEW_TOKENS, eos_token_ids=caption_eos_ids(tokenizer),
                                 stop_strings=CAPTION_STOP_STRINGS)
                    audits.append(audit)
                    try:
                        reduced.append(single_paragraph(raw))
                        break
                    except ValueError as exc:
                        audit["rejected_reason"] = str(exc)
                        last_error = exc
                else:
                    raise ValueError(f"Qwen summary failed caption checks: {last_error}")
            if len(reduced) >= len(current):
                raise ValueError("Caption summary reduction made no progress.")
            current = reduced
            level += 1
        return single_paragraph(current[0]), dict(method="qwen_caption_reduction", levels=level, generations=audits)

    def encode_text(self, text):
        return pool_text(text, self.processor.tokenizer, self.model.model, self.device,
                         DEFAULT_SPEC["text_chunk_tokens"])
