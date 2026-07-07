"""Generate a labeled (question, tier) training set for the complexity classifier.

Prompts the LLM to produce varied questions for each tier's definition, seeded
with a few hand-written examples. Writes data/classifier_train.jsonl.

Usage: python scripts/generate_classifier_data.py [n_per_tier]
"""
import json
import sys

from pydantic import BaseModel

from app.llm import get_llm

OUT_PATH = "data/classifier_train.jsonl"

TIER_DEFS = {
    1: "Factual lookup answerable from a single passage: 'what/who/when/where is X', "
       "a definition, a single fact. No cross-referencing.",
    2: "Multi-hop reasoning: connect facts across sections, trace how X relates to Y, "
       "resolve a chain of references, or explain why an outcome follows from earlier facts.",
    3: "Synthesis/critique across the whole document or documents: compare, contrast, "
       "summarize, critique, discuss, or evaluate arguments and themes.",
}

# Hand-seeded anchors so the classes are grounded even if generation drifts.
SEEDS = {
    1: ["Who is referred to as 'the woman' by Sherlock Holmes?", "What is self-attention?"],
    2: ["Why does Holmes stage a fake fire at Irene Adler's house?",
        "How does the encoder output feed into the decoder's attention?"],
    3: ["Discuss why Irene Adler ultimately outsmarts Holmes despite his plan.",
        "Compare and critique the arguments made across the documents."],
}


class _Questions(BaseModel):
    questions: list[str]


def main(n_per_tier: int = 25) -> None:
    gen = get_llm().with_structured_output(_Questions)
    rows = []
    for tier, definition in TIER_DEFS.items():
        out = gen.invoke(
            f"Generate {n_per_tier} diverse example questions a user might ask about "
            f"documents (e.g. novels, research papers), all of this complexity type:\n\n"
            f"{definition}\n\nVary the topic and phrasing. Return only the questions."
        )
        questions = SEEDS[tier] + out.questions
        for q in questions:
            rows.append({"question": q, "tier": tier})
        print(f"tier {tier}: {len(questions)} questions")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(rows)} labeled questions to {OUT_PATH}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    main(n)
