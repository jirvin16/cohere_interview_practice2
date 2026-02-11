from .types import RetrievedChunk


def build_prompt(query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
    context_lines: list[str] = []
    for i, item in enumerate(retrieved_chunks, start=1):
        context_lines.append(f"[{i}] Source: {item.chunk.doc_id} (score={item.score:.3f})")
        context_lines.append(item.chunk.text)
        context_lines.append("")

    context = "\n".join(context_lines).strip()

    return (
        "You are a QA assistant. Answer using only the provided context. "
        "If the answer is not in the context, say you do not know. "
        "Cite sources with bracketed numbers like [1], [2].\n\n"
        f"Question:\n{query}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )
