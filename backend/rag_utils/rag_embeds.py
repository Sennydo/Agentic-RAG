from fastembed import TextEmbedding

# Relative imports when loaded as the rag_utils package; flat when run as a
# script from inside rag_utils/.
try:
    from .parsedoc import *
    from .ragmodel import RagBlock
    from .node_extract import *
    from .vector_db import *
except ImportError:
    from parsedoc import *
    from ragmodel import RagBlock
    from node_extract import *
    from vector_db import *


# Lazy singleton for the BGE model: loading it is expensive, so do it once on
# first use instead of at import time or on every embed_blocks call.
_embed_model = None

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embed_model


# Turn RagBlocks into embeddings: serialize each block to a storage dict, then
# run its embedding text through the BGE model. Returns the dicts + vectors.
def embed_blocks(blocks: list[RagBlock]):
    values = [block_store(block) for block in blocks]
    model = _get_embed_model()
    embeds = []

    for val in values:
        embeds.append(list(model.embed([val["embedding_text"]]))[0])

    return values, embeds


# Write the embedded blocks into a Chroma collection: ids, documents, the
# embedding vectors, and flattened metadata (source, type, heading, etc.).
def store_vals(values, embeds, collection):
    collection.add(
        ids=[v["id"] for v in values],
        documents = [v["embedding_text"] for v in values],
        embeddings = [e.tolist() for e in embeds],
        metadatas = [{
            "source_path": v["source_path"],
            "block_type": v["block_type"],
            "heading_path": str(v["heading_path"]),
            **v["metadata"]
        } for v in values]

    )
    ##Additional print
    print("Embed stored")


##what do i have:
# rag block
