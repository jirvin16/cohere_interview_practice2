import numpy as np

from .types import Chunk, RetrievedChunk


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec) + 1e-12
    doc_norms = np.linalg.norm(matrix, axis=1) + 1e-12
    return (matrix @ query_vec) / (doc_norms * query_norm)


class Retriever:
    def __init__(self, chunks: list[Chunk], chunk_embeddings: np.ndarray) -> None:
        if len(chunks) != len(chunk_embeddings):
            raise ValueError("chunks and chunk_embeddings must have the same length")
        self.chunks = chunks
        self.chunk_embeddings = chunk_embeddings

    def retrieve(self, query_embedding: np.ndarray, k: int = 3) -> list[RetrievedChunk]:
        if len(self.chunks) == 0:
            return []

        k = max(1, min(k, len(self.chunks)))
        similarities = _cosine_similarity(query_embedding, self.chunk_embeddings)
        top_idx = np.argsort(similarities)[::-1][:k]
        retrieved = [
            RetrievedChunk(chunk=self.chunks[idx], score=float(similarities[idx]))
            for idx in top_idx
            if float(similarities[idx]) > 0.0
        ]

        if retrieved:
            return retrieved

        # Fall back to the best-scoring chunk even if scores are zero/negative.
        best_idx = int(np.argmax(similarities))
        return [RetrievedChunk(chunk=self.chunks[best_idx], score=float(similarities[best_idx]))]
