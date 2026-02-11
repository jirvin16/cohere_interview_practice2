from dataclasses import dataclass

from .chunking import chunk_documents
from .embedder import TfidfEmbedder
from .generator import GroundedGenerator
from .prompting import build_prompt
from .retriever import Retriever
from .types import Document


@dataclass
class RAGResult:
    answer: str
    prompt: str
    citations: list[dict]


class RAGPipeline:
    def __init__(self, documents: list[Document], chunk_size: int = 120, overlap: int = 30) -> None:
        if not documents:
            raise ValueError("At least one document is required")

        self.documents = documents
        self.chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        self.embedder = TfidfEmbedder()

        chunk_texts = [chunk.text for chunk in self.chunks]
        chunk_embeddings = self.embedder.fit_transform(chunk_texts)
        self.retriever = Retriever(self.chunks, chunk_embeddings)
        self.generator = GroundedGenerator()

    def run(self, query: str, top_k: int = 3) -> RAGResult:
        query_embedding = self.embedder.transform([query])[0]
        retrieved = self.retriever.retrieve(query_embedding=query_embedding, k=top_k)
        prompt = build_prompt(query, retrieved)
        answer = self.generator.generate(query, retrieved)

        citations = [
            {
                "index": i,
                "doc_id": item.chunk.doc_id,
                "chunk_id": item.chunk.chunk_id,
                "score": round(item.score, 4),
                "text": item.chunk.text,
            }
            for i, item in enumerate(retrieved, start=1)
        ]

        return RAGResult(answer=answer, prompt=prompt, citations=citations)
