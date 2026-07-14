import app.api.v1.endpoints.query as query_module
from app.api.v1.endpoints.query import strip_think
from tests.api.conftest import TEST_DOC_NAME, MD_V1, upload


# The LLM call is mocked so tests are fast, deterministic, and don't require
# Ollama. Retrieval (BGE embedding + Chroma) and context assembly stay real.
class FakeResponse:
    content = "<think>chain of thought here</think>The animal is the axolotl."


class FakeChain:
    def __init__(self):
        self.last_input = None

    def invoke(self, prompt_vars, config=None):
        self.last_input = prompt_vars
        return FakeResponse()


def test_strip_think():
    assert strip_think("<think>hmm\nmultiline</think>  answer  ") == "answer"
    assert strip_think("no think tags") == "no think tags"


def test_query_returns_answer_and_citations(client, collection, clean_test_doc, monkeypatch):
    upload(client, MD_V1)

    fake_chain = FakeChain()
    # Router mocked to True so this test keeps exercising the RAG branch
    # without a live Ollama call; the real judge is llama3.2:3b tool-calling.
    monkeypatch.setattr(query_module, "route_query", lambda q: True)
    monkeypatch.setattr(
        query_module, "chat_essentials",
        lambda model_name, prompt_config: (None, None, fake_chain),
    )

    resp = client.post("/api/v1/query/", json={"q": "What is the pytest test animal?"})
    assert resp.status_code == 200
    body = resp.json()

    # <think> block stripped from the served answer
    assert body["response"] == "The animal is the axolotl."

    # the chain was invoked with the retrieved context and the user's question
    assert "axolotl" in fake_chain.last_input["context"]
    assert fake_chain.last_input["text"] == "What is the pytest test animal?"

    # citations carry the original filename, and the context string is
    # labelled with it (not the uuid upload path)
    top = body["citations"][0]
    assert top["source_name"] == TEST_DOC_NAME
    assert top["line_start"] is not None
    assert TEST_DOC_NAME in body["context"]
    assert body["route"] == "rag"


def test_query_direct_route_skips_retrieval(client, monkeypatch):
    fake_chain = FakeChain()
    monkeypatch.setattr(query_module, "route_query", lambda q: False)
    monkeypatch.setattr(
        query_module, "chat_essentials",
        lambda model_name, prompt_config: (None, None, fake_chain),
    )

    resp = client.post("/api/v1/query/", json={"q": "hey, how's it going?"})
    assert resp.status_code == 200
    body = resp.json()

    assert body["route"] == "direct"
    assert body["citations"] == []
    assert body["context"] == ""
    assert body["response"] == "The animal is the axolotl."

    # the model received the query as-is: no retrieved context
    assert fake_chain.last_input == {"text": "hey, how's it going?"}


def test_query_requires_json_body(client):
    resp = client.post("/api/v1/query/", json={})
    assert resp.status_code == 422
