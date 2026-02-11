from .types import Chunk, Document


def chunk_documents(documents: list[Document], chunk_size: int = 120, overlap: int = 30) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for doc in documents:
        words = doc.text.split()
        for i, start in enumerate(range(0, len(words), step)):
            window = words[start : start + chunk_size]
            if not window:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::chunk-{i}",
                    doc_id=doc.doc_id,
                    text=" ".join(window),
                )
            )
    return chunks
