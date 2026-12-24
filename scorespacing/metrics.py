"""Benchmark metrics for ChartQA, DocVQA and VQAv2 complementary pairs."""

from __future__ import annotations

import re
from collections import defaultdict
from statistics import mean
from typing import Iterable, Optional, Sequence

_ANSWER_PREFIX = re.compile(r"^(?:the answer is\b|(?:final )?answer\s*:)\s*:?[ \t\n]*", re.I)


def answer_text(text: str, *, first_line: bool = False) -> str:
    s = _ANSWER_PREFIX.sub("", str(text).strip())
    if first_line and "\n" in s:
        s = s.split("\n", 1)[0]
    return " ".join(s.split())


def _to_float_pix2struct(text: str) -> Optional[float]:
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def eval_chartqa_relaxed(pred: str, answers: Sequence[str], max_relative_change: float = 0.05) -> float:
    """Exact upstream Pix2Struct / lmms-eval 5%-tolerance relaxed accuracy for ChartQA."""
    p = str(pred).strip()
    p_num = _to_float_pix2struct(p)
    for target in answers:
        t = str(target).strip()
        t_num = _to_float_pix2struct(t)
        if p_num is not None and t_num:
            if abs(p_num - t_num) / abs(t_num) <= max_relative_change:
                return 1.0
        elif p.lower() == t.lower():
            return 1.0
    return 0.0


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def eval_docvqa_anls(pred: str, answers: Sequence[str], threshold: float = 0.5) -> float:
    """Standard DocVQA Average Normalized Levenshtein Similarity (ANLS)."""
    p = answer_text(pred).lower()
    best = 0.0
    for ans in answers:
        t = " ".join(str(ans).lower().split())
        if p and t:
            distance = _levenshtein(p, t) / max(len(p), len(t))
            if distance < threshold:
                best = max(best, 1.0 - distance)
    return best


_VQA_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't", "isnt": "isn't",
    "shouldnt": "shouldn't", "wasnt": "wasn't", "werent": "weren't", "wont": "won't",
    "wouldnt": "wouldn't", "im": "i'm", "ive": "i've", "thats": "that's", "whats": "what's",
}
_VQA_NUMBERS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_VQA_ARTICLES = {"a", "an", "the"}
_VQA_PUNCT = re.compile(r"""[;/\[\]"{}()=+\\_><@`?!]|\.(?!\d)|(?<!\d)-(?!\d)|(?<=\d)-""")


def _norm_vqa_raw(text: str) -> str:
    s = str(text).lower().replace("\u2019", "'").replace("\u2212", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s).replace(",", " ")
    s = _VQA_PUNCT.sub(" ", s)
    return " ".join(
        _VQA_CONTRACTIONS.get(tok, _VQA_NUMBERS.get(tok, tok))
        for tok in s.split()
        if tok not in _VQA_ARTICLES
    )


def norm_vqa_answer(text: str) -> str:
    return _norm_vqa_raw(answer_text(text, first_line=True))


def eval_vqav2_single(pred: str, answers: Sequence[str]) -> float:
    """Single-image VQAv2 leave-one-out consensus accuracy over 10 annotators."""
    p = norm_vqa_answer(pred)
    n = len(answers)
    if not p or not n:
        return 0.0
    matches = sum(1 for a in answers if _norm_vqa_raw(a) == p)
    return (matches * min(max(matches - 1, 0) / 3.0, 1.0) + (n - matches) * min(matches / 3.0, 1.0)) / n


def summarize_vqav2_pairs(records: Iterable[dict]) -> dict[str, float]:
    """Compute Pair Accuracy and Same-Answer Collapse rate on VQAv2 complementary pairs."""
    by_pair = defaultdict(list)
    for r in records:
        by_pair[r["pair_id"]].append(r)
    hits, collapses = [], []
    for pair in by_pair.values():
        if len(pair) != 2:
            continue
        p0 = norm_vqa_answer(pair[0]["pred"])
        p1 = norm_vqa_answer(pair[1]["pred"])
        hits.append(float(p0 == pair[0]["pair_answer"] and p1 == pair[1]["pair_answer"]))
        collapses.append(float(bool(p0) and p0 == p1))
    return {
        "n_pairs": len(hits),
        "pair_acc": round(mean(hits) * 100.0, 2) if hits else 0.0,
        "collapse_rate": round(mean(collapses) * 100.0, 2) if collapses else 0.0,
    }
