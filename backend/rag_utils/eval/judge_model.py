"""
The LLM judge and the four generation metrics (DeepEval).

Judge model choice: the judge must return clean, schema-shaped JSON for every
metric step. deepseek-r1 fights that (it wants to emit <think> blocks), and
letting the generator grade its own answers is bad practice anyway — so the
default judge is a different local model. Swap JUDGE_MODEL for a stronger
teacher (or a cloud model) for more reliable scores.
"""

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import OllamaModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
JUDGE_MODEL = "llama3.1:latest"
OLLAMA_URL = "http://localhost:11434"


def make_judge():
    # temperature=0: the judge should be as deterministic as an LLM gets.
    return OllamaModel(model=JUDGE_MODEL, base_url=OLLAMA_URL, temperature=0)


def make_metrics(judge):
    """The four Layer A generation metrics, keyed by report name.

    - faithfulness:      is every claim in the answer supported by the retrieved context?
    - answer_relevancy:  does the answer actually address the question?
    - context_precision: did the relevant chunks rank above the irrelevant ones?
    - context_recall:    does the retrieved context cover the ground-truth answer?
    """
    common = {"model": judge, "include_reason": True, "async_mode": False}
    return {
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "context_precision": ContextualPrecisionMetric(**common),
        "context_recall": ContextualRecallMetric(**common),
    }
