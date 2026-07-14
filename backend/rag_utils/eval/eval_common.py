"""
Shared pieces of the Layer A eval harness.

Both eval scripts (retrieval + generation) need the same three things:
the sys.path bootstrap so the app modules import, a fresh eval collection
built from the corpus, and the labeled qa.jsonl rows. They live here once
so the two scripts can't drift apart.
"""

import json
import os
import sys
from pathlib import Path

# Make the sibling app modules importable when the eval scripts run as
# `python eval/<script>.py`. Must happen before the app imports below.
RAG_UTILS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAG_UTILS))

# All data lives in the repo-level data/ dir (eval/ is at
# backend/rag_utils/eval/, so parents[3] is the repo root). chdir to the root
# so the corpus path passed to handleMarkdown is repo-relative — that exact
# string is stamped into every chunk id and must match qa.jsonl's gold ids.
REPO_ROOT = Path(__file__).resolve().parents[3]
os.chdir(REPO_ROOT)

import chromadb
from parsedoc import handleMarkdown
from rag_embeds import embed_blocks, store_vals
from vector_db import BGEEmbeddingFunction

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Eval corpus: FIFA World Cup (96 chunks). To use another corpus, swap CORPUS
# and QA_PATH together, since chunk ids embed the corpus path.
CORPUS = REPO_ROOT / "data" / "corpus" / "fifa_world_cup.md"
QA_PATH = REPO_ROOT / "data" / "datasets" / "qa.jsonl"
DB_PATH = REPO_ROOT / "data" / "chroma"             # same on-disk chroma dir the app uses


# ---------------------------------------------------------------------------
# Corpus -> fresh eval collection (ids match the dataset exactly)
# ---------------------------------------------------------------------------
def build_eval_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Rebuild from scratch every run: fine-tuning / re-chunking would otherwise
    # leave stale vectors behind (the re-embed gotcha).
    try:
        client.delete_collection("eval_collection")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="eval_collection",
        embedding_function=BGEEmbeddingFunction(),
    )

    # handleMarkdown reads relative to cwd AND stamps the given path into every
    # block id — so pass the repo-relative path (cwd is REPO_ROOT, set above)
    # to match the dataset ids.
    blocks = handleMarkdown(CORPUS.relative_to(REPO_ROOT).as_posix())
    values, embeds = embed_blocks(blocks)
    store_vals(values, embeds, collection)
    print(f"Indexed {len(values)} chunks into eval_collection\n")
    return collection


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_qa(qa_path=QA_PATH):
    rows = []
    with open(qa_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_answerable(qa_path=QA_PATH):
    # Only answerable questions have gold chunks; unanswerable ones are
    # for generation/faithfulness eval, not retrieval.
    return [row for row in load_qa(qa_path) if row.get("relevant_chunk_ids")]


def load_unanswerable(qa_path=QA_PATH):
    return [row for row in load_qa(qa_path) if not row.get("relevant_chunk_ids")]
