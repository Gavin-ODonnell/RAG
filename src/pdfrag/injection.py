"""Prompt-injection scoring for ingested chunks.

``DebertaScanner`` runs a text-classification model that labels text as
``SAFE`` or ``INJECTION`` and returns the probability of ``INJECTION``. The
model library is imported lazily so that importing this module stays cheap.
"""

INJECTION_LABEL = "INJECTION"
SAFE_LABEL = "SAFE"
MAX_LENGTH = 512
BATCH_SIZE = 16
# Window length in tokens. The classifier's verdict is diluted by surrounding
# text: an attack sharing a full 512-token window with ordinary prose can score
# under 0.5, while 256-token windows still score it near 1.0. Shorter windows
# raise false positives on ordinary text, so this is the measured middle.
WINDOW_TOKENS = 256
# Tokens shared by neighbouring windows, so an attack split across a window
# boundary is still seen whole by one of them.
WINDOW_OVERLAP = 64
# Headroom for decode/re-encode not round-tripping to exactly the same tokens.
WINDOW_MARGIN = 16


def _load_pipeline(model_name: str, device: str):
    from transformers import pipeline

    return pipeline("text-classification", model=model_name, device=device)


class DebertaScanner:
    """``InjectionScanner`` backed by a deberta prompt-injection classifier.

    A text longer than ``WINDOW_TOKENS`` is split into overlapping windows,
    every window is scored, and the text gets its highest window score. Scoring
    the whole chunk at once would let an attack hide behind enough harmless
    text: past 512 tokens it is truncated away, and below that it is diluted.
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self._pipeline = _load_pipeline(model_name, device)

    def score(self, texts: list[str]) -> list[float]:
        """Probability (0..1) that each text is a prompt-injection attempt, in input order."""
        texts = list(texts)
        if not texts:
            return []
        windows: list[str] = []
        owners: list[int] = []
        for index, text in enumerate(texts):
            for window in self._windows(text):
                windows.append(window)
                owners.append(index)
        outputs = self._pipeline(
            windows, truncation=True, max_length=MAX_LENGTH, batch_size=BATCH_SIZE, top_k=None
        )
        scores = [0.0] * len(texts)
        for index, output in zip(owners, outputs, strict=True):
            scores[index] = max(scores[index], _injection_probability(output))
        return scores

    def _windows(self, text: str) -> list[str]:
        """``text`` itself if it fits one window, else overlapping windows covering all of it."""
        tokenizer = getattr(self._pipeline, "tokenizer", None)
        if tokenizer is None:
            return [text]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        size = min(WINDOW_TOKENS, MAX_LENGTH - tokenizer.num_special_tokens_to_add() - WINDOW_MARGIN)
        if len(ids) <= size:
            return [text]
        step = size - WINDOW_OVERLAP
        windows = []
        start = 0
        while True:
            windows.append(tokenizer.decode(ids[start : start + size]))
            if start + size >= len(ids):
                return windows
            start += step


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
