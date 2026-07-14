# data — corpora, labeled datasets, and generated stores

All data lives outside `backend/` and `frontend/` and the code points here via
config (`CHROMA_DB_PATH` / `UPLOAD_DIR` in `backend/.env`, path constants in
`backend/rag_utils/eval/eval_common.py`).

```
data/
├── corpus/
│   ├── fifa_world_cup.md        # themed corpus: FIFA World Cup history 1930–2022 (96 chunks)
│   └── testdoc.md               # tiny demo doc (6 chunks) used by the library demo scripts
├── datasets/
│   └── qa.jsonl                 # 60 answerable + 5 unanswerable labeled questions (FIFA)
├── chroma/                      # persistent Chroma store (gitignored; rebuilt by ingesting)
└── uploads/                     # raw files received by /ingest (gitignored; auto-created)
```

## The corpus

`corpus/fifa_world_cup.md` covers every tournament through 2022, famous
matches, records, awards, and player profiles — 96 blocks through the app's
own parser. The theme was chosen because the facts are dense, entity-heavy,
and full of similar-but-different chunks (22 tournaments that all "have a
final and a top scorer"), which is exactly what makes retrieval hard and hard
negatives easy to mine.

## The dataset

Schema is documented in `backend/rag_utils/eval/README.md`. One convention
matters:

> **Chunk ids embed the parse path.** Blocks get ids like
> `data/corpus/fifa_world_cup.md: id - 42` because the corpus must be parsed
> as `handleMarkdown("data/corpus/fifa_world_cup.md")` **from the repo root**
> (handleMarkdown reads relative to cwd, and stamps the path it was given into
> every id — `eval_common.py` chdirs to the repo root for exactly this
> reason). Parse it with any other path string and the ids won't match the
> dataset.

Every `relevant_chunk_ids` entry was verified against the actually-parsed
corpus (all 96 ids resolve, and each question's key term appears in its gold
chunks). Brittleness note: the ids are positional, so re-chunking the corpus
invalidates them.

## How it gets used

`backend/rag_utils/eval/eval_common.py` points `CORPUS` and `QA_PATH` at these
files; run the eval scripts for a baseline (see the eval README for commands
and recorded numbers). If you ever train on this corpus (e.g. an embedding
fine-tune), treat qa.jsonl as the **held-out eval set** — never train on these
questions.
