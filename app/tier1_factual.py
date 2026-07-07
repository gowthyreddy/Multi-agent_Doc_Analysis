"""Tier 1: simple factual questions. One retrieval + one LLM call."""
from app.llm import get_llm
from app.retrieval import get_store


def answer_factual(question: str) -> dict:
    docs = get_store().retrieve(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = (
        f"Answer the question using only the context below.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    reply = get_llm().invoke(prompt)
    return {
        "answer": reply.content,
        "sources": [d.metadata.get("source", "") for d in docs],
        "contexts": [d.page_content for d in docs],
        "llm_calls": 1,
    }
