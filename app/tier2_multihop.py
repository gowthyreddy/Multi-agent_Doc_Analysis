"""Tier 2: multi-hop questions. A ReAct agent reasons + retrieves 2-4 times."""
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from app.llm import get_llm
from app.retrieval import get_store


def answer_multihop(question: str) -> dict:
    seen_sources: list[str] = []
    seen_contexts: list[str] = []

    @tool
    def retrieve(query: str) -> str:
        """Retrieve relevant document chunks for a query."""
        docs = get_store().retrieve(query, k=4)
        seen_sources.extend(d.metadata.get("source", "") for d in docs)
        seen_contexts.extend(d.page_content for d in docs)
        return "\n\n".join(d.page_content for d in docs)

    agent = create_react_agent(get_llm(), tools=[retrieve])
    result = agent.invoke({"messages": [("user", question)]})
    messages = result["messages"]

    final = next(m for m in reversed(messages) if isinstance(m, AIMessage))
    llm_calls = sum(1 for m in messages if isinstance(m, AIMessage))

    return {
        "answer": final.content,
        "sources": sorted(set(seen_sources)),
        "contexts": seen_contexts,
        "llm_calls": llm_calls,
    }
