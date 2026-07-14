"""
Runs the REAL app path for one question: retrieve -> build context -> generate.

The generation eval must score what the app actually produces, so this reuses
question_query / context_chain / chat_essentials from retrieval.py — and the
app's own GROUNDED_PROMPT, so the eval and the serving path can't drift apart.
The only eval-specific part is stripping deepseek-r1's <think> reasoning block
so the judge only sees the final answer.
"""

import re

from eval_common import RAG_UTILS  # noqa: F401  (runs the sys.path bootstrap)
from retrieval import (
    GROUNDED_PROMPT,
    REFUSAL_TEXT,
    build_prompt,
    chat_essentials,
    context_chain,
    question_query,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GENERATOR_MODEL = "deepseek-r1:8b"                  # same model the app serves with
TOP_K = 5                                           # same depth the retrieval eval reports at


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def strip_think(text):
    # deepseek-r1 wraps its chain-of-thought in <think>...</think>; the judge
    # should only score the final answer.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def looks_like_refusal(answer):
    return REFUSAL_TEXT in answer.lower()


def make_generator_chain():
    _, _, chain = chat_essentials(GENERATOR_MODEL, GROUNDED_PROMPT)
    return chain


# ---------------------------------------------------------------------------
# One question through the full pipeline
# ---------------------------------------------------------------------------
def answer_one(question, collection, chain):
    """Returns (contexts, answer): the retrieved chunk texts and the generated answer."""
    res = question_query(question, TOP_K, collection)
    contexts = res["documents"][0]

    context = context_chain(res)  # same cited context string the app sends
    response = chain.invoke(build_prompt(context, question))
    return contexts, strip_think(response.content)
