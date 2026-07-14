from fastapi import APIRouter, File, UploadFile, HTTPException
from rag_utils.parsedoc import handleMarkdown
from rag_utils.rag_embeds import embed_blocks, store_vals
from app.api.deps import get_collection
from app.core.config import settings

import hashlib
import uuid

# Uploads live in the repo-level data/ dir; settings resolves the configured
# path against backend/, so it doesn't depend on where uvicorn was launched.
file_save_dir = settings.upload_path

router = APIRouter(
    prefix="/ingest",
    tags=["ingest"]
)

@router.post("/")
def sendDoc(file: UploadFile = File(...)):

    if not file.filename.endswith(".md"):
        raise HTTPException(
            status_code=400,
            detail="Only .md files are allowed"
        )

    try:
        content = file.file.read()
        doc_hash = hashlib.sha256(content).hexdigest()
        collection = get_collection()

        # Hash-skip: exact same content was already ingested — return early
        # (checked before saving so no orphan upload file is written).
        existing = collection.get(where={"doc_hash": doc_hash}, limit=1)
        if existing["ids"]:
            return {
                "message": "Document already ingested",
                "duplicate": True,
                "fileName": file.filename
            }

        # Replace-by-name: an edited version of this filename supersedes the
        # old blocks (no-op if this name was never ingested).
        collection.delete(where={"source_name": file.filename})

        savePath = createMdFile(content)
        storeFileToEmbeds(savePath, file.filename, doc_hash, collection)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ingest failed: {e}"
        )

    return {
        "message": "Markdown has been uploaded and ingested",
        "duplicate": False,
        "fileName": file.filename
    }

def createMdFile(content):
    file_save_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{uuid.uuid4()}.md"
    savePath = file_save_dir / file_name

    ##No checks, assumes md is correct

    with open(savePath, "wb") as f:
        f.write(content)

    return savePath

def storeFileToEmbeds(savePath, original_name, doc_hash, collection):
    blocks = handleMarkdown(str(savePath))

    # Tag each block with the original filename (for citations) and the
    # document hash (for dedup); block_store spreads metadata into Chroma.
    for block in blocks:
        block.metadata["source_name"] = original_name
        block.metadata["doc_hash"] = doc_hash

    vals, embeds = embed_blocks(blocks)
    store_vals(vals, embeds, collection)
