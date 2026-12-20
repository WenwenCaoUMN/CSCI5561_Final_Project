"""Single-paragraph caption policy, independent of native feature signatures."""
import re

TEXT_REFRESH_POLICY_ID = "qwen25omni_title_description_single_paragraph_v1"
SUMMARY_PROMPT = (
    "Combine the chronological video-segment captions below into exactly one concise English paragraph. "
    "Describe the main visible actions, objects, and clearly reported sounds. Use only information in the "
    "captions; do not infer extra events. Remove repetition while preserving important changes. "
    "Output only the paragraph, without a title, timestamps, bullet points, questions, offers of help, "
    "speaker labels, or further conversation. End after the paragraph.\n\nSegment captions:\n"
)
SUMMARY_INPUT_TOKENS = 2048
SUMMARY_MAX_NEW_TOKENS = 192
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]")
ROLE = re.compile(r"(?:^|\s)(?:Human|User|Assistant)\s*:|(?:^|\n)\s*Human\s*$|<\|im_start\|>", re.I | re.M)


def single_paragraph(raw):
    if not isinstance(raw, str):
        raise ValueError("Caption output must be text.")
    boundary = ROLE.search(raw)
    text = raw[:boundary.start()] if boundary else raw
    text = " ".join(text.split()).strip()
    if not text or not re.search(r"[A-Za-z]", text):
        raise ValueError("Caption is empty or has no English text.")
    if CJK.search(text):
        raise ValueError("Caption contains CJK text despite the English-only instruction.")
    if "?" in text or "\uff1f" in text:
        raise ValueError("Caption contains a question.")
    if re.search(r"\b(feel free to|let me know|how can i help|if you have any (?:other )?questions)\b", text, re.I):
        raise ValueError("Caption contains conversational boilerplate.")
    if re.match(r"(?:#{1,6}\s|[-*]\s|(?:caption|description)\s*:)", text, re.I):
        raise ValueError("Caption must be a paragraph without a heading or list.")
    return text


def validate_paragraph(text):
    if single_paragraph(text) != text:
        raise ValueError("Stored caption must already be cleaned into one paragraph.")
    return text


def summary_groups(captions, tokenizer, budget=SUMMARY_INPUT_TOKENS):
    """Bound text-only reduction inputs without dropping later video segments."""
    groups, group, count = [], [], 0
    for caption in captions:
        size = len(tokenizer(caption, add_special_tokens=False)["input_ids"]) + 8
        if size > budget:
            raise ValueError("A segment caption exceeds the summary input budget.")
        if group and count + size > budget:
            groups.append(group)
            group, count = [], 0
        group.append(caption)
        count += size
    if group:
        groups.append(group)
    return groups
