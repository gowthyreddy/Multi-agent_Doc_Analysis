"""Auto-generate a RAGAS eval set from whatever's already ingested into FAISS.

Samples random chunks, asks the LLM for one question + ground-truth answer
per chunk (answerable from that chunk alone), writes data/eval_set.jsonl.

Usage: python scripts/generate_eval_set.py [n_samples]
"""
import json
import random
import sys

from pydantic import BaseModel

from app.llm import get_llm
from app.retrieval import get_store

OUT_PATH = "data/eval_set.jsonl"


class _QAPair(BaseModel):
    question: str
    ground_truth: str


def main(n_samples: int = 15) -> None:
    store = get_store()._store
    if store is None:
        raise SystemExit("No documents ingested yet — run ingestion first.")

    docs = [d for d in store.docstore._dict.values() if len(d.page_content) > 200]
    sample = random.sample(docs, min(n_samples, len(docs)))

    generator = get_llm().with_structured_output(_QAPair)
    pairs = []
    for doc in sample:
        qa = generator.invoke(
            "Write one question that is answerable using only the passage below, "
            "and the ground-truth answer to it.\n\nPassage:\n" + doc.page_content
        )
        pairs.append({"question": qa.question, "ground_truth": qa.ground_truth})
        print(f"  Q: {qa.question}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(f"\nWrote {len(pairs)} eval questions to {OUT_PATH}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    main(n)
