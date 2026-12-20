"""Prompt-injection scoring for ingested chunks.

``DebertaScanner`` runs a text-classification model that labels text as
``SAFE`` or ``INJECTION`` and returns the probability of ``INJECTION``. The
model library is imported lazily so that importing this module stays cheap.
"""

INJECTION_LABEL = "INJECTION"
SAFE_LABEL = "SAFE"
MAX_LENGTH = 512
BATCH_SIZE = 16


def _load_pipeline(model_name: str, device: str):
    from transformers import pipeline

    return pipeline("text-classification", model=model_name, device=device)


class DebertaScanner:
    """``InjectionScanner`` backed by a deberta prompt-injection classifier.

    Texts longer than the model's 512-token window are truncated, so only the
    start of a long chunk is scored.
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self._pipeline = _load_pipeline(model_name, device)

    def score(self, texts: list[str]) -> list[float]:
        """Probability (0..1) that each text is a prompt-injection attempt, in input order."""
        texts = list(texts)
        if not texts:
            return []
        outputs = self._pipeline(
            texts, truncation=True, max_length=MAX_LENGTH, batch_size=BATCH_SIZE, top_k=None
        )
        return [_injection_probability(out) for out in outputs]


def _injection_probability(output) -> float:
    """Read the INJECTION probability from one pipeline result.

    ``output`` is either a list of ``{"label", "score"}`` dicts (every label) or a
    single dict (top label only); for a top label of ``SAFE`` the injection
    probability is ``1 - score``.
    """
    labels = output if isinstance(output, list) else [output]
    scores = {item["label"].upper(): float(item["score"]) for item in labels}
    if INJECTION_LABEL in scores:
        return scores[INJECTION_LABEL]
    if SAFE_LABEL in scores:
        return 1.0 - scores[SAFE_LABEL]
    raise ValueError(f"unexpected classifier labels: {sorted(scores)}")
