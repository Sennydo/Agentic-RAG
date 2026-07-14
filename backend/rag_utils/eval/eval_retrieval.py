"""
Layer A - retrieval evaluation harness (no LLM, deterministic).

For each labeled question it calls the same retrieval path the app uses
(question_query) and checks WHERE the gold chunk landed in the ranked results,
then reports recall@k, MRR, and nDCG averaged over the question set.

Run from the rag_utils folder:
    python eval/eval_retrieval.py

It builds a dedicated 'eval_collection' from the corpus so the stored chunk
ids line up exactly with the relevant_chunk_ids in the dataset. It never
touches the app's 'start_collection'.
"""

import math

from eval_common import build_eval_collection, load_answerable
from retrieval import question_query

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
K_VALUES = (1, 3, 5)                                # recall@k / nDCG@k to report
MAX_K = max(K_VALUES)                               # how deep to retrieve


# ---------------------------------------------------------------------------
# Metrics  (retrieved: ranked list of ids; relevant: set of gold ids)
# ---------------------------------------------------------------------------
def recall_at_k(retrieved, relevant, k):
    return 1.0 if any(cid in relevant for cid in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved, relevant):
    for rank, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    # Binary relevance: gain 1 for a gold chunk, 0 otherwise; discounted by log2(rank+1).
    dcg = 0.0
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    # Ideal DCG: all gold chunks packed at the top.
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    collection = build_eval_collection()
    questions = load_answerable()

    totals = {f"recall@{k}": 0.0 for k in K_VALUES}
    totals["MRR"] = 0.0
    totals[f"nDCG@{MAX_K}"] = 0.0

    misses = []
    for row in questions:
        res = question_query(row["question"], MAX_K, collection)
        retrieved = res["ids"][0]
        relevant = set(row["relevant_chunk_ids"])

        for k in K_VALUES:
            totals[f"recall@{k}"] += recall_at_k(retrieved, relevant, k)
        rr = reciprocal_rank(retrieved, relevant)
        totals["MRR"] += rr
        totals[f"nDCG@{MAX_K}"] += ndcg_at_k(retrieved, relevant, MAX_K)

        if rr == 0.0:
            misses.append((row["id"], row["question"]))

    n = len(questions)
    print(f"Retrieval eval over {n} answerable questions")
    print("-" * 40)
    for name, total in totals.items():
        print(f"{name:>10}: {total / n:.3f}")

    if misses:
        print("\nGold chunk never retrieved (rank > {}):".format(MAX_K))
        for qid, q in misses:
            print(f"  {qid}: {q}")


if __name__ == "__main__":
    main()
