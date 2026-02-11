# Simple Retrieval-Augmented QA System

This project implements a simple Retrieval-Augmented Generation (RAG) pipeline that:

- loads `.txt` documents
- chunks and embeds document text
- retrieves top relevant chunks for a query
- constructs a grounded prompt
- generates a context-grounded answer
- returns answer + citations

## Project Structure

```text
.
├── data/
│   └── documents/
├── src/
│   └── simple_rag/
│       ├── chunking.py
│       ├── cli.py
│       ├── embedder.py
│       ├── generator.py
│       ├── loader.py
│       ├── pipeline.py
│       ├── prompting.py
│       ├── retriever.py
│       └── types.py
└── pyproject.toml
```

## Setup with uv

1. Create a virtual environment:

```bash
uv venv
```

2. Activate it:

```bash
source .venv/bin/activate
```

3. Install the project and dependencies:

```bash
uv pip install -e .
```

## Run the Pipeline

```bash
simple-rag --docs-dir data/documents --query "How does RAG work?" --top-k 3 --show-prompt
```

Equivalent module invocation:

```bash
python -m simple_rag.cli --docs-dir data/documents --query "How does RAG work?" --top-k 3
```

## Output

The CLI prints:

- `Answer`: grounded response with citation markers like `[1]`
- `Citations`: JSON array including source document IDs, chunk IDs, retrieval scores, and chunk text

## Notes

- This implementation uses TF-IDF vectors as embeddings for a lightweight, local setup.
- The generator is deterministic and grounded in retrieved text.
