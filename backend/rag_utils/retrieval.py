#For retrieval from vector db
import ast

# Relative import when loaded as the rag_utils package; flat when run as a
# script from inside rag_utils/.
try:
    from .vector_db import db_connection, BGE_QUERY_PREFIX
except ImportError:
    from vector_db import db_connection, BGE_QUERY_PREFIX

# Grounded RAG prompt: answer ONLY from the retrieved context, with an explicit
# refusal path. eval/eval_generation.py imports this so the eval always scores
# the exact prompt the app serves (baseline recorded 2026-07-11).
REFUSAL_TEXT = "not in the provided context"
GROUNDED_PROMPT = (
    "Answer the question using ONLY the context below. "
    "If the context does not contain the answer, reply exactly: "
    + REFUSAL_TEXT + "\n\n"
    "Context:\n{context}\n\nQuestion:\n{text}"
)

# Direct (no-retrieval) prompt: when the agent router judges a query as not
# needing the knowledge base, it goes to the answering model as-is.
DIRECT_PROMPT = "{text}"

# client, collection = db_connection()
def question_query(q: str, top_k: int, collection):
    # Prefix the query (and only the query) so BGE embeds it the way it was
    # trained to match passages; the stored documents stay unprefixed.
    res = collection.query(
        query_texts=[BGE_QUERY_PREFIX + q],
        n_results=top_k
    )

    return res

def retrieve_quality(q, top_k, collection):
    res = question_query(q,top_k, collection)
    for r in res:
        print(r)

def context_chain(results):

    parts = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    for text, metadata, distance in zip(documents, metadatas, distances):

        pt = []
        # Prefer the original filename (set by the ingest endpoint); fall back
        # to source_path for blocks stored before source_name existed.
        pt.append(metadata.get("source_name") or metadata["source_path"])
        if "order" in metadata:
            pt.append("Order-" + str(metadata["order"]))
        if "line_end" in metadata and "line_start" in metadata:
            pt.append(f"{metadata["line_start"]} - {metadata["line_end"]}")
        
        pt_str = ":".join(pt)

        context_text = f"{pt_str}\n{text}"
        parts.append(context_text)

    return "\n\n---\n\n".join(parts)

def chat_essentials(model_name: str, prompt_config: str):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import ChatOllama

    model = ChatOllama(model=model_name, temperature=0.6)
    prompt = ChatPromptTemplate.from_template(prompt_config)
    chain = prompt | model

    return model, prompt, chain

def build_prompt(context, q):
    return {"context": context, "text": q}

def print_format_model_response(response):
    content = response.content
    metadata = response.response_metadata
    usage = response.usage_metadata

    print(f"Content:\n{content}\n\n")
    print(f"Metadata:\n")
    for key, val in metadata.items():
        print(f"{key}: {val}\n")

    print(f"Usage: {usage}")

## Model variants langchain

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

if __name__ == "__main__":

    # model, prompt, chain = chat_essentials("deepseek-r1:8b", "{text}")
    # response = chain.invoke({"text": "What is 2+2 from spongebob"})

    # content = response.content
    # metadata = response.response_metadata
    # usage = response.usage_metadata

    # print(f"Content:\n{content}\n\n")
    # print(f"Metadata:\n")
    # for key, val in metadata.items():
    #     print(f"{key}: {val}\n")

    client, collection = db_connection()
    res = question_query("what is this about", 5, collection)
    ans = context_chain(res)
    #print(ans)

    model_name = "deepseek-r1:8b"
    model, prompt, chain = chat_essentials(model_name, GROUNDED_PROMPT)

    res = chain.invoke(build_prompt(ans, "What is the doc saying"))
    print_format_model_response(res)

