"""Complexity classifier: routes a question to tier 1/2/3.

If a trained model exists (data/classifier.joblib, a LogisticRegression over
question embeddings — see scripts/train_classifier.py), use it. Otherwise fall
back to nearest-anchor cosine similarity. Either way it's one embedding call,
no LLM, so routing is nearly free.
"""
import os
from functools import lru_cache

import numpy as np
from langchain_ollama import OllamaEmbeddings

from app.config import settings

MODEL_PATH = "data/classifier.joblib"

ANCHORS: dict[int, list[str]] = {
    1: [
        "What is X?",
        "Define this term.",
        "What does the document say about this topic?",
        "When was the report published?",
        "Who is the author of this section?",
    ],
    2: [
        "How does X relate to Y across different sections?",
        "What is the connection between these two concepts in different chapters?",
        "Trace how this idea evolves from the introduction to the conclusion.",
        "Why does the conclusion depend on an assumption made earlier?",
    ],
    3: [
        "Compare and contrast the arguments in document A and document B.",
        "Summarize the key findings across all the documents.",
        "Critique the methodology described across these reports.",
        "Synthesize the main themes across the uploaded documents.",
    ],
}

_anchor_vecs: np.ndarray | None = None
_anchor_tiers: list[int] = []


@lru_cache(maxsize=1)
def _get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.ollama_embed_model, base_url=settings.ollama_base_url)


def _load_anchors() -> None:
    global _anchor_vecs, _anchor_tiers
    if _anchor_vecs is not None:
        return
    texts, tiers = [], []
    for tier, questions in ANCHORS.items():
        texts.extend(questions)
        tiers.extend([tier] * len(questions))
    vecs = np.array(_get_embeddings().embed_documents(texts))
    _anchor_vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    _anchor_tiers = tiers


@lru_cache(maxsize=1)
def _get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    import joblib

    return joblib.load(MODEL_PATH)


def classify_complexity(question: str) -> int:
    """Return the tier (1, 2, or 3) for a question."""
    q = np.array(_get_embeddings().embed_query(question))
    model = _get_model()
    if model is not None:
        return int(model.predict(q.reshape(1, -1))[0])
    # fallback: nearest anchor by cosine similarity
    _load_anchors()
    q = q / np.linalg.norm(q)
    sims = _anchor_vecs @ q
    return _anchor_tiers[int(np.argmax(sims))]
