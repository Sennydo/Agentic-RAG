"""
Layer A - generation evaluation harness (LLM-as-judge, via DeepEval).

For each labeled question it runs the REAL app path (retrieve -> context ->
generate), wraps the result in a DeepEval test case, and has a judge model
score faithfulness, answer relevancy, context precision, and context recall.
The unanswerable rows are scored differently: there the pass condition is
that the generator refuses instead of hallucinating.

Run from the rag_utils folder (both Ollama models must be pulled):
    python eval/eval_generation.py        # full run (slow: ~10 judge calls/question)
    python eval/eval_generation.py 3      # smoke test on the first 3 questions

Unlike the retrieval eval this is slow and not perfectly deterministic —
the judge is an LLM. Treat small score movements as noise; trends are the signal.
"""

import sys

from deepeval.test_case import LLMTestCase

from eval_common import build_eval_collection, load_answerable, load_unanswerable
from generate_answers import answer_one, looks_like_refusal, make_generator_chain
from judge_model import make_judge, make_metrics


# ---------------------------------------------------------------------------
# Scoring one question
# ---------------------------------------------------------------------------
def build_test_case(row, contexts, answer):
    return LLMTestCase(
        input=row["question"],
        actual_output=answer,
        expected_output=row["ground_truth_answer"],
        retrieval_context=contexts,
    )


def score_case(metrics, case):
    """Returns {metric_name: score-or-None}; None means the judge call failed."""
    scores = {}
    for name, metric in metrics.items():
        try:
            metric.measure(case)
            scores[name] = metric.score
        except Exception as e:
            print(f"    ! {name} failed: {e}")
            scores[name] = None
    return scores


# ---------------------------------------------------------------------------
# The two question sets
# ---------------------------------------------------------------------------
def run_answerable(rows, collection, chain, metrics):
    all_scores = []
    for row in rows:
        contexts, answer = answer_one(row["question"], collection, chain)
        scores = score_case(metrics, build_test_case(row, contexts, answer))
        all_scores.append(scores)

        line = "  ".join(
            f"{name}={score:.2f}" if score is not None else f"{name}=ERR"
            for name, score in scores.items()
        )
        print(f"{row['id']}: {line}")
    return all_scores


def run_unanswerable(rows, collection, chain):
    # No gold chunks exist, so the context metrics are meaningless here.
    # The pass condition is simply: did the generator refuse?
    results = []
    for row in rows:
        _, answer = answer_one(row["question"], collection, chain)
        refused = looks_like_refusal(answer)
        results.append(refused)
        verdict = "refused (pass)" if refused else f"ANSWERED (fail): {answer[:80]}"
        print(f"{row['id']}: {verdict}")
    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def print_averages(all_scores, metric_names):
    print("\nGeneration eval averages")
    print("-" * 40)
    for name in metric_names:
        values = [s[name] for s in all_scores if s[name] is not None]
        errors = len(all_scores) - len(values)
        avg = sum(values) / len(values) if values else float("nan")
        suffix = f"   ({errors} judge errors skipped)" if errors else ""
        print(f"{name:>18}: {avg:.3f}{suffix}")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    collection = build_eval_collection()
    chain = make_generator_chain()
    metrics = make_metrics(make_judge())

    answerable = load_answerable()[:limit]
    unanswerable = load_unanswerable()[:limit]

    print(f"Scoring {len(answerable)} answerable questions (LLM judge, be patient)")
    all_scores = run_answerable(answerable, collection, chain, metrics)
    print_averages(all_scores, metrics.keys())

    print(f"\nRefusal check over {len(unanswerable)} unanswerable questions")
    refusals = run_unanswerable(unanswerable, collection, chain)
    print(f"{'refusal rate':>18}: {sum(refusals)}/{len(refusals)}")


if __name__ == "__main__":
    main()
