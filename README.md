# Local RAG Pipeline with Agentic Routing

Upload a markdown document, ask questions about it in a chat UI, and get
answers with line-level citations — running entirely on your own machine.
An LLM router first decides whether a question even needs the documents:
small talk goes straight to the model, document questions go through
retrieval, and answers that aren't supported by the documents are refused
instead of guessed.

```
Markdown file ─ parse ─ chunk (heading + line metadata)
   ▼
BGE-small embeddings → Chroma vector store
   ▼
User query → agentic router (llama3.2:3b, tool call = "needs documents")
   │  no  → query goes to the model as-is, retrieval skipped
   │  yes → top-5 similarity search → context with citations → grounded prompt
   ▼
Ollama deepseek-r1:8b → answer (+ citations, or an explicit refusal)
```

## Why

**The plain reason.** Language models confidently make things up when asked
about documents they have never seen, and sending private files to a cloud
API is not always acceptable. This system reads your documents locally,
answers only what it can back up with a citation to the exact file and
lines, and nothing ever leaves your machine.

**The technical reason.** Retrieval-augmented generation grounds the model
in your data, but two things are usually missing from toy RAG builds:
routing and measurement. Retrieving for every input wastes time and can
inject irrelevant context into questions that don't need it, so a small
tool-calling judge model decides per-query whether to retrieve (the tool is
never executed — the model *choosing to call it* is the decision, and at 3B
it co-resides in VRAM with the 8B answering model instead of forcing a swap
per request). And instead of asserting quality, the repo measures it: a
labeled 65-question dataset gives reproducible retrieval baselines
(recall@5 0.933, MRR 0.817 on a 96-chunk corpus) plus LLM-as-judge
generation metrics, and every request is traced in Langfuse. Full
methodology in [`backend/rag_utils/eval/README.md`](backend/rag_utils/eval/README.md).

## What's here

```
├── backend/
│   ├── app/                 # FastAPI: POST /api/v1/ingest/ (upload, dedup) and POST /api/v1/query/
│   ├── rag_utils/           # parsing, chunking, embeddings, vector store, retrieval, agent router
│   ├── rag_utils/eval/      # eval harness: recall@k / MRR / nDCG + LLM-as-judge metrics
│   └── tests/api/           # endpoint tests (LLM + router mocked; embedding + Chroma real)
├── frontend/                # Next.js chat UI with document upload
├── data/                    # demo corpus (FIFA World Cup history), labeled QA dataset (see data/README.md)
└── writeups/                # Langfuse trace captures below
```

The routing is visible directly in the Langfuse traces — the RAG route runs
router → retrieval → generation, the direct route has no retrieval span:

![RAG route: router → retrieval → generation](writeups/ragrouterhit.png)

![Direct route: router → generation, retrieval skipped](writeups/ragrouternohit.png)

![Retrieval span detail: retrieved chunks with distances](writeups/ragretrievalinfo.png)

## Reproduce it

Prereqs: Python 3.11+, Node 18+, and [Ollama](https://ollama.com) with the
two models pulled:

```powershell
ollama pull deepseek-r1:8b
ollama pull llama3.2:3b
```

**1. Backend** (from `backend/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env          # Langfuse keys optional; tracing no-ops without them
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

**2. Ingest the demo corpus and query it** (API docs at http://localhost:8000/docs):

```powershell
curl.exe -X POST http://localhost:8000/api/v1/ingest/ -F "file=@..\data\corpus\fifa_world_cup.md"
curl.exe -X POST http://localhost:8000/api/v1/query/ -H "Content-Type: application/json" -d "{\"q\": \"Who won the 2018 FIFA World Cup final?\"}"
```

The response includes the answer, the retrieved context, citations
(file, heading, line span), and which route the query took (`rag` or
`direct` — try `"hey, how's it going?"` to see the router skip retrieval).

**3. Frontend** (from `frontend/`):

```powershell
npm install
echo NEXT_PUBLIC_API_URL=http://localhost:8000 > .env.local
npm run dev                     # http://localhost:3000
```

**4. Tests and evals** (from `backend/`):

```powershell
.\.venv\Scripts\python.exe -m pytest tests\api                 # 8 tests, no Ollama needed
.\.venv\Scripts\python.exe rag_utils\eval\eval_retrieval.py    # reproduces the retrieval baseline
.\.venv\Scripts\python.exe rag_utils\eval\eval_generation.py   # LLM-as-judge (slow; needs llama3.1 pulled)
```
