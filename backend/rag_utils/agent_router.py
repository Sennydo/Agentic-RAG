# Agentic routing: a small tool-capable LLM judges whether a query needs the
# document knowledge base before any retrieval runs. The search_documents tool
# is never executed — the model *deciding to call it* is the routing signal.
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# deepseek-r1 can't emit tool calls in Ollama, and a second 8B model won't stay
# resident next to it in 12 GB VRAM — so routing uses a small dedicated judge.
ROUTER_MODEL = "llama3.2:3b"

ROUTER_SYSTEM = (
    "You route questions for a document Q&A system. The knowledge base "
    "contains documents the user has uploaded. If the question asks about "
    "facts or content that could plausibly be found in those documents, call "
    "search_documents. For greetings, small talk, or questions about you as "
    "an assistant, answer directly without calling any tool. Be decisive."
)


@tool
def search_documents(query: str) -> str:
    """Search the user's uploaded documents for facts needed to answer the query."""
    return ""


def route_query(q: str, model_name: str = ROUTER_MODEL) -> bool:
    """Return True if the router model decides the query needs RAG retrieval."""
    # num_ctx=2048: the router only sees the system prompt + one question. At
    # Ollama's 16k default its KV cache balloons to ~4 GB, which no longer
    # co-fits with deepseek-r1 (7.5 GB loaded) in 12 GB VRAM and forces a
    # model swap on every request — the exact thing the small judge avoids.
    model = ChatOllama(model=model_name, temperature=0, num_ctx=2048).bind_tools(
        [search_documents]
    )
    msg = model.invoke([SystemMessage(ROUTER_SYSTEM), HumanMessage(q)])
    return bool(msg.tool_calls)
