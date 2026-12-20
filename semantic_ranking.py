"""Hybrid ranking over saved Omni features and existing searchable metadata.

No model training or feature writes. Source variants share one search result.
The vector component remains Omni cosine; lexical evidence uses BM25 and the
two rankings are combined with weighted reciprocal rank fusion.
"""

from collections import Counter
import math
from pathlib import Path
import re

import torch


STOP_WORDS = set("a an and are as at be been being by can could did do does for from had has have he her him his how i if in into is it its just may me my no not of on or our out she so some than that the their them there these they this those to up us was we were what when where which who will with would you your video videos segment segments shows showing see seen visible audible someone person".split())


def source_key(record):
    path = record.get("video_path") or record.get("filename") or record.get("title", "")
    return re.sub(r"_(vis_aud_d|vis_d|aud_d)$", "", Path(path).stem)


def clean_description(description):
    """Remove dialogue continuations per timestamped segment for lexical search only."""
    segments = re.split(r"\[\d+(?:\.\d+)?-\d+(?:\.\d+)?s\]\s*", description or "")
    cleaned = []
    for segment in segments:
        segment = re.split(r"\b(?:Human|Assistant|User)\s*:", segment, maxsplit=1, flags=re.I)[0]
        segment = re.split(r"\b(?:If you have any other questions|What do you think about|Do you have any other questions)\b", segment, maxsplit=1, flags=re.I)[0]
        if segment.strip():
            cleaned.append(segment.strip())
    return " ".join(cleaned)


def tokens(text):
    result = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 5 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
            if len(word) > 2 and word[-1] == word[-2]:
                word = word[:-1]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        if len(word) > 4 and word.endswith("e"):
            word = word[:-1]
        result.append(word)
    return result


class HybridTextIndex:
    def __init__(self, records):
        groups = {}
        for record in records:
            groups.setdefault(source_key(record), []).append(record)
        self.records, vectors, self.titles, self.descriptions = [], [], [], []
        self.variant_counts = []
        for key in sorted(groups):
            variants = sorted(groups[key], key=lambda r: (Path(r.get("video_path", r.get("filename", ""))).stem != key,
                                                         r.get("video_path", r.get("filename", ""))))
            self.records.append(variants[0])
            self.variant_counts.append(len(variants))
            normalized = torch.nn.functional.normalize(torch.stack([r["embedding"].float() for r in variants]), dim=1)
            vectors.append(torch.nn.functional.normalize(normalized.mean(0), dim=0))
            self.titles.append(Counter(tokens(variants[0]["title"])))
            # Original captions are preferred; degraded captions are still used when
            # an original is absent or has no description.
            description = next((r.get("description", "") for r in variants if r.get("description")), "")
            self.descriptions.append(Counter(tokens(clean_description(description))))
        self.vectors = torch.stack(vectors)
        self.lengths = [sum(c.values()) for c in self.descriptions]
        self.average_length = max(1, sum(self.lengths) / len(self.lengths))
        self.df = Counter()
        for title, description in zip(self.titles, self.descriptions):
            self.df.update(set(title) | set(description))

    def lexical_scores(self, query):
        terms = set(tokens(query))
        scores = []
        for title, description, length in zip(self.titles, self.descriptions, self.lengths):
            score = 0.0
            for term in terms:
                idf = math.log1p((len(self.records) - self.df[term] + 0.5) / (self.df[term] + 0.5))
                for weight, counts, normalization in ((2.0, title, 1.0),
                                                     (1.0, description, 0.8 + 0.2 * length / self.average_length)):
                    count = counts[term]
                    if count:
                        score += weight * idf * count * 2.2 / (count + 1.2 * normalization)
            scores.append(score)
        return scores

    def rank(self, query, query_embedding, top_k):
        q = torch.nn.functional.normalize(query_embedding.float(), dim=0)
        cosine = (self.vectors @ q).tolist()
        lexical = self.lexical_scores(query)
        semantic_order = sorted(range(len(self.records)), key=lambda i: (-cosine[i], self.records[i]["video_path"]))
        lexical_order = sorted((i for i in range(len(self.records)) if lexical[i] > 0),
                               key=lambda i: (-lexical[i], self.records[i]["video_path"]))
        # Rank fusion avoids interpreting raw cosine and BM25 as comparable scales.
        # Fixed weights and rank constant are independent of dataset topic labels.
        rank_constant, lexical_weight, semantic_weight = 20.0, 2.0, 1.0
        scores = [0.0] * len(self.records)
        for rank, index in enumerate(semantic_order, 1):
            scores[index] += semantic_weight / (rank_constant + rank)
        for rank, index in enumerate(lexical_order, 1):
            scores[index] += lexical_weight / (rank_constant + rank)
        scale = (rank_constant + 1) / (lexical_weight + semantic_weight if lexical_order else semantic_weight)
        order = sorted(range(len(self.records)), key=lambda i: (-scores[i], self.records[i]["video_path"]))
        return [dict(self.records[i], score=scores[i]*scale, semantic_score=cosine[i],
                     lexical_score=lexical[i], variant_count=self.variant_counts[i],
                     retrieval_method="hybrid") for i in order[:top_k]]
