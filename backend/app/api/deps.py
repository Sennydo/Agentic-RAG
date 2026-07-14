from functools import lru_cache

from app.core.config import settings


# Shared Chroma collection for the RAG endpoints. lru_cache makes this a lazy
# singleton: the first request pays the cost of opening the client and loading
# the BGE embedding model; every later request reuses them. The import is
# inside the function so merely importing deps.py stays side-effect free.
@lru_cache
def get_collection():
    from rag_utils.vector_db import db_connection

    client, collection = db_connection(path=str(settings.chroma_path))
    return collection
