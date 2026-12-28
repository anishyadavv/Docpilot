"""Pure-Python Okapi BM25 lexical scorer."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving hyphenated codes like ERR-429-BEDROCK."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory Okapi BM25 index over tenant-filtered chunks."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs_tokens = [tokenize(doc) for doc in documents]
        self.num_docs = len(self.docs_tokens)
        self.doc_lengths = [len(t) for t in self.docs_tokens]
        self.avg_dl = (sum(self.doc_lengths) / self.num_docs) if self.num_docs else 0.0
        self.term_freqs = [Counter(t) for t in self.docs_tokens]

        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Return BM25 relevance score for every document in order."""
        if self.num_docs == 0:
            return []
        q_tokens = tokenize(query)
        scores = [0.0] * self.num_docs
        if not q_tokens or self.avg_dl == 0.0:
            return scores

        for idx, tf in enumerate(self.term_freqs):
            dl = self.doc_lengths[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            total = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            scores[idx] = total
        return scores
