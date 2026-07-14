from fastapi import APIRouter
from pydantic import BaseModel
# GROUNDED_PROMPT is the canonical serving prompt — the eval harness imports
# the same constant, so eval scores exactly what this endpoint serves.
from rag_utils.retrieval import (
    question_query,
    context_chain,
    chat_essentials,
    build_prompt,
    GROUNDED_PROMPT,
    DIRECT_PROMPT,
)
from rag_utils.agent_router import route_query
from app.api.deps import get_collection
# get_client() must be called inside the endpoint, not at module import time:
# the singleton is only registered once lifespan() constructs Langfuse().
from langfuse import get_client
from langfuse.langchain import CallbackHandler
import re

router = APIRouter(
    prefix="/query",
    tags=["query"]
)

model_name = "deepseek-r1:8b"

class QueryRequest(BaseModel):
    q: str

def strip_think(text):
    # deepseek-r1 wraps its chain-of-thought in <think>...</think>; the judge
    # should only score the final answer.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

@router.post("/")
def queryQuestion(req: QueryRequest):
    collection = get_collection()
    langfuse = get_client()

    # The root span's input/output become the trace-level I/O in the UI.
    with langfuse.start_as_current_observation(
        as_type="span", name="rag-query", input={"q": req.q}
    ) as root_span:
        # Agentic routing: a small judge model decides whether this query
        # needs the knowledge base at all (tool call = yes, see agent_router).
        with langfuse.start_as_current_observation(
            as_type="span", name="router", input={"q": req.q}
        ) as router_span:
            needs_rag = route_query(req.q)
            router_span.update(output={"route": "rag" if needs_rag else "direct"})

        if not needs_rag:
            _, _, chain = chat_essentials(model_name=model_name, prompt_config=DIRECT_PROMPT)
            response = chain.invoke(
                {"text": req.q},
                config={"callbacks": [CallbackHandler()]},
            )
            llm_response_no_think = strip_think(response.content)
            root_span.update(output=llm_response_no_think)
            return {
                "context": "",
                "citations": [],
                "response": llm_response_no_think,
                "route": "direct",
            }

        # Retrieval gets its own span so a bad answer can be diagnosed as a
        # retrieval failure (wrong chunks / high distances) vs a generation
        # failure (right chunks, bad answer).
        with langfuse.start_as_current_observation(
            as_type="span",
            name="retrieval",
            input={"q": req.q, "top_k": 5},
        ) as retrieval_span:
            embed_res = question_query(q=req.q, top_k=5, collection=collection)
            context = context_chain(results=embed_res)
            retrieval_span.update(output={
                "documents": embed_res["documents"][0],
                "distances": embed_res["distances"][0],
                "metadatas": embed_res["metadatas"][0],
            })

        _, _, chain = chat_essentials(model_name=model_name, prompt_config=GROUNDED_PROMPT)

        # The handler records the rendered prompt, model params, token usage,
        # and latency as a generation nested under rag-query.
        response = chain.invoke(
            build_prompt(context, req.q),
            config={"callbacks": [CallbackHandler()]},
        )

        llm_response_no_think = strip_think(response.content)
        root_span.update(output=llm_response_no_think)

    citations = [
        {
            "source_name": m.get("source_name"),
            "source_path": m.get("source_path"),
            "heading_path": m.get("heading_path"),
            "order": m.get("order"),
            "line_start": m.get("line_start"),
            "line_end": m.get("line_end"),
        }
        for m in embed_res["metadatas"][0]
    ]

    return {
        "context": context,
        "citations": citations,
        "response": llm_response_no_think,
        "route": "rag",
    }
