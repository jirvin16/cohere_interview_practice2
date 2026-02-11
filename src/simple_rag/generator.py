import re
from collections import Counter

from .types import RetrievedChunk


class GroundedGenerator:
    """A minimal, deterministic answer generator grounded in retrieved context."""

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        if not retrieved_chunks:
            return "I do not know based on the provided context."

        query_terms = {t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) > 2}
        best_sentence = ""
        best_score = -1
        best_citation = 1

        for idx, item in enumerate(retrieved_chunks, start=1):
            sentences = re.split(r"(?<=[.!?])\s+", item.chunk.text)
            for sentence in sentences:
                sentence_terms = re.findall(r"[a-zA-Z0-9]+", sentence.lower())
                overlap = query_terms.intersection(sentence_terms)
                if not overlap:
                    continue
                term_counts = Counter(sentence_terms)
                score = sum(term_counts[t] for t in overlap)
                if score > best_score:
                    best_score = score
                    best_sentence = sentence.strip()
                    best_citation = idx

        if not best_sentence:
            return "I do not know based on the provided context."

        return f"{best_sentence} [{best_citation}]"
