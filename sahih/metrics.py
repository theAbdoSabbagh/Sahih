"""Corpus WER and whole-sentence diagnostics, without Arabic normalization."""
from rapidfuzz.distance import Levenshtein


def score(refs, predictions):
    if not refs or len(refs) != len(predictions):
        raise ValueError("Expected matching, non-empty lists")
    errors = sum(Levenshtein.distance(r.split(), p.split()) for r, p in zip(refs, predictions))
    words = sum(len(r.split()) for r in refs)
    exact = sum(r == p for r, p in zip(refs, predictions))
    return {"errors": errors, "words": words, "wer": 100 * errors / words,
                "exact": 100 * exact / len(refs), "matches": exact}
