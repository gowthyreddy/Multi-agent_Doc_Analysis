"""Tier 3: synthesis/critique questions. planner -> retrieval -> reasoning -> critic."""
from pydantic import BaseModel

from app.llm import get_llm
from app.retrieval import get_store


class _SubQuestions(BaseModel):
    sub_questions: list[str]


def answer_synthesis(question: str) -> dict:
    # 1. planner: break the question into sub-questions to research
    planner = get_llm().with_structured_output(_SubQuestions)
    plan = planner.invoke(
        f"Break this question into 2-4 focused sub-questions to research "
        f"across the documents:\n\n{question}"
    )

    # 2. retrieval: gather context for each sub-question
    sources: list[str] = []
    raw_contexts: list[str] = []
    context_blocks = []
    for sub_q in plan.sub_questions:
        docs = get_store().retrieve(sub_q, k=4)
        sources.extend(d.metadata.get("source", "") for d in docs)
        raw_contexts.extend(d.page_content for d in docs)
        context_blocks.append(f"[{sub_q}]\n" + "\n".join(d.page_content for d in docs))
    context = "\n\n".join(context_blocks)

    # 3. reasoning: draft an answer from the gathered context
    draft = get_llm().invoke(
        f"Using the research below, draft an answer to: {question}\n\n{context}"
    ).content

    # 4. critic/refinement: check the draft against the context, fix gaps
    final = get_llm().invoke(
        f"Question: {question}\n\nDraft answer:\n{draft}\n\n"
        f"Context used:\n{context}\n\n"
        f"Critique the draft for unsupported claims or missing angles, then "
        f"rewrite it as the final, well-supported answer."
    ).content

    return {
        "answer": final,
        "sources": sorted(set(sources)),
        "contexts": raw_contexts,
        "llm_calls": 3,
    }
