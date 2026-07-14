import chromadb
import os
from pathlib import Path
from fastembed import TextEmbedding
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

# Default Chroma location: the repo-level data/ dir (this file lives at
# backend/rag_utils/, so parents[2] is the repo root). Overridable via the
# CHROMA_DB_PATH env var or the `path` argument to db_connection — the app
# passes settings.chroma_path explicitly.
DEFAULT_CHROMA_PATH = Path(__file__).resolve().parents[2] / "data" / "chroma"

# BGE models expect this prefix on QUERIES ONLY — stored documents are embedded
# without it. Applied in retrieval.question_query, the one retrieval entry
# point, so every query is embedded the same way the model expects.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# Chroma embedding function backed by fastembed's BAAI/bge-small-en-v1.5 model.
# Passing this to the collection makes Chroma embed both documents and queries
# with BGE instead of its built-in default model, so query vectors share the
# same space as blocks stored via store_vals. name()/get_config()/
# build_from_config() let Chroma persist and reload the EF with the collection.
class BGEEmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def __call__(self, input: Documents) -> Embeddings:
        return [e.tolist() for e in self._model.embed(list(input))]

    @staticmethod
    def name() -> str:
        return "bge_fastembed"

    def get_config(self):
        return {"model_name": self._model_name}

    @staticmethod
    def build_from_config(config):
        return BGEEmbeddingFunction(model_name=config["model_name"])


# Open (or create) a persistent Chroma client and collection on disk, verify
# the connection with a heartbeat, and return the client + collection.
def db_connection(path=None):
    if path is None:
        path = os.environ.get("CHROMA_DB_PATH") or DEFAULT_CHROMA_PATH
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_or_create_collection(
        name="start_collection",
        embedding_function=BGEEmbeddingFunction(),
    )

    try:
        client.heartbeat()
        print(f"Client connected")
    except Exception as e:
        print("Something failed")

    return client, collection


# Insert a single example document into the collection (smoke-test / demo).
def fill_text(collection):
    collection.add(
        ids=["id1"],
        documents=["This is an example document"]
    )


# Run a sample similarity query against the collection and print the results.
def basic_query(collection):
    res = collection.query(
        query_texts=["This is an"],
        n_results=2
    )

    print(res)


# Module-level demo run: connect, add an example doc, then query it.

if __name__ == "__main__":
    client, collection = db_connection()

    fill_text(collection)
    basic_query(collection)
