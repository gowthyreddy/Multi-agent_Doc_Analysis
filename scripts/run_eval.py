"""Run the eval set through the actual adaptive pipeline, score with DeepEval.

Usage: python scripts/run_eval.py [path/to/eval_set.jsonl]
"""
import json
import sys

from app.classifier import classify_complexity
from app.evaluation import evaluate_answers
from app.tier1_factual import answer_factual
from app.tier2_multihop import answer_multihop
from app.tier3_synthesis import answer_synthesis

EVAL_SET_PATH = "data/eval_set.jsonl"
_TIERS = {1: answer_factual, 2: answer_multihop, 3: answer_synthesis}


def main(path: str = EVAL_SET_PATH) -> None:
    with open(path, encoding="utf-8") as f:
        eval_set = [json.loads(line) for line in f if line.strip()]

    records = []
    for item in eval_set:
        question = item["question"]
        tier = classify_complexity(question)
        result = _TIERS[tier](question)
        print(f"[tier {tier}, {result['llm_calls']} llm calls] {question}")
        records.append(
            {
                "question": question,
                "answer": result["answer"],
                "contexts": result["contexts"] or [""],
                "ground_truth": item["ground_truth"],
            }
        )

    scores = evaluate_answers(records)
    print("\n--- DeepEval scores per question ---")
    for row in scores:
        print(row)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else EVAL_SET_PATH
    main(path)
