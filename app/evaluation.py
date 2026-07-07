"""Offline DeepEval quality evaluation — not called on the request path.

Run this against a batch of question/answer/context/ground-truth records
(e.g. from scripts/run_eval.py) to score faithfulness, answer relevancy,
and contextual precision. Uses the same local Ollama model as judge —
no OpenAI key needed.
"""
from deepeval.metrics import AnswerRelevancyMetric, ContextualPrecisionMetric, FaithfulnessMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from app.config import settings
from app.llm import get_llm


class OllamaDeepEvalLLM(DeepEvalBaseLLM):
    def load_model(self):
        return get_llm()

    def generate(self, prompt: str, schema=None):
        llm = self.load_model()
        if schema is not None:
            return llm.with_structured_output(schema).invoke(prompt)
        return llm.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None):
        llm = self.load_model()
        if schema is not None:
            return await llm.with_structured_output(schema).ainvoke(prompt)
        return (await llm.ainvoke(prompt)).content

    def get_model_name(self):
        return settings.ollama_chat_model


def evaluate_answers(records: list[dict]) -> list[dict]:
    """records: [{question, answer, contexts: list[str], ground_truth}, ...]"""
    judge = OllamaDeepEvalLLM()
    metrics = [
        FaithfulnessMetric(model=judge),
        AnswerRelevancyMetric(model=judge),
        ContextualPrecisionMetric(model=judge),
    ]

    results = []
    for r in records:
        case = LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            retrieval_context=r["contexts"],
            expected_output=r.get("ground_truth"),
        )
        row = {"question": r["question"]}
        for m in metrics:
            m.measure(case)
            row[m.__class__.__name__] = round(m.score, 3)
        results.append(row)
    return results
