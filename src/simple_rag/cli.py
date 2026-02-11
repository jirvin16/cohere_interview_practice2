import argparse
import json

from .loader import load_documents_from_dir
from .pipeline import RAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a simple RAG QA pipeline")
    parser.add_argument("--docs-dir", required=True, help="Directory containing .txt documents")
    parser.add_argument("--query", required=True, help="User question")
    parser.add_argument("--top-k", type=int, default=3, help="How many chunks to retrieve")
    parser.add_argument("--show-prompt", action="store_true", help="Print constructed prompt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_documents_from_dir(args.docs_dir)
    pipeline = RAGPipeline(documents)
    result = pipeline.run(query=args.query, top_k=args.top_k)

    if args.show_prompt:
        print("=== Prompt ===")
        print(result.prompt)
        print()

    print("=== Answer ===")
    print(result.answer)
    print()

    print("=== Citations ===")
    print(json.dumps(result.citations, indent=2))


if __name__ == "__main__":
    main()
