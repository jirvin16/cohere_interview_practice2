from pathlib import Path
from typing import Iterable

from .types import Document


def load_documents_from_dir(directory: str | Path) -> list[Document]:
    path = Path(directory)
    docs: list[Document] = []

    for txt_file in sorted(path.glob("*.txt")):
        text = txt_file.read_text(encoding="utf-8").strip()
        if text:
            docs.append(Document(doc_id=txt_file.name, text=text))

    return docs


def load_documents_from_strings(items: Iterable[tuple[str, str]]) -> list[Document]:
    documents: list[Document] = []
    for doc_id, text in items:
        clean_text = text.strip()
        if clean_text:
            documents.append(Document(doc_id=doc_id, text=clean_text))
    return documents
