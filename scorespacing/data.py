"""Unified benchmark dataset loaders and clean query-span extraction."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple, TypeVar

PROMPT_SUFFIX: Dict[str, str] = {
    "chartqa": "Answer with a single word, phrase, or number only. Do not explain.",
    "docvqa": "Extract the exact short answer from the document image. Do not explain.",
    "vqav2_pairs": "Answer the question using a single word or short phrase only.",
}


def build_prompt(dataset: str, question: str) -> str:
    suffix = PROMPT_SUFFIX.get(dataset, "Answer concisely.")
    return f"{question.strip()}\n{suffix}"


def records_digest(records: Sequence[dict]) -> str:
    """Hash ordered inputs, targets and image bytes independently of the local data root."""
    digest = hashlib.sha256()
    images = {}
    for row in records:
        fields = {key: row.get(key) for key in (
            "id", "pair_id", "question_id", "question", "answers", "multiple_choice_answer",
            "majority_answer", "pair_answer", "subset",
        )}
        if row.get("image"):
            path = Path(row["image"])
            if path not in images:
                image_hash = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1 << 20), b""):
                        image_hash.update(chunk)
                images[path] = image_hash.hexdigest()
            fields["image_sha256"] = images[path]
        digest.update(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def fingerprint_ids(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()[:16]


def fingerprint_records(records: Sequence[dict]) -> str:
    """Content-aware dataset fingerprint that preserves resample identity even with sequential sample IDs."""
    return fingerprint_ids([
        f"{r['id']}:{r['question_id']}" if r.get("question_id") is not None else str(r["id"])
        for r in records
    ])


_T = TypeVar("_T")


def _stratified_limit(items: Sequence[_T], limit: int, group_key: Callable[[_T], object]) -> List[_T]:
    """Deterministically select up to `limit` items preserving group proportions."""
    if not limit or limit >= len(items):
        return list(items)
    groups: Dict[object, List[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        groups[group_key(item)].append(idx)
    order = [((j + 0.5) / len(group), idx) for group in groups.values() for j, idx in enumerate(group)]
    return [items[idx] for _, idx in sorted(order)[:limit]]


def load_records(data_dir: Path, dataset: str, limit: int = 0) -> Tuple[List[dict], dict, str]:
    """Load prepared benchmark records from `<data_dir>/<dataset>/{meta.json,records.jsonl}`."""
    root = Path(data_dir) / dataset
    meta_path = root / "meta.json"
    jsonl_path = root / "records.jsonl"
    records: List[dict] = []
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            records = json.load(f)
    elif jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        raise FileNotFoundError(
            f"Prepared benchmark file not found under {root} (expected meta.json or records.jsonl)."
        )
    for rec in records:
        img = rec.get("image")
        if img and not Path(img).is_absolute():
            cand = root / img
            rec["image"] = str((cand if cand.is_file() else Path(data_dir) / img).resolve())
        ans = rec.get("answers", [])
        rec["answers"] = [str(a["answer"] if isinstance(a, dict) else a) for a in ans]

    if dataset == "vqav2_pairs":
        from collections import Counter
        from scorespacing.metrics import norm_vqa_answer

        def _majority_pair_answer(rec: dict) -> str:
            preferred = rec.get("multiple_choice_answer") or rec.get("majority_answer") or rec.get("pair_answer")
            if preferred:
                return norm_vqa_answer(str(preferred))
            counts = Counter(norm_vqa_answer(a) for a in rec.get("answers", []) if norm_vqa_answer(a))
            if not counts:
                return ""
            top = counts.most_common(2)
            return "" if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]

        by_pair: Dict[object, List[dict]] = {}
        pair_order: List[object] = []
        for rec in records:
            pid = rec.get("pair_id")
            if pid is None:
                raise ValueError(f"VQAv2 record {rec.get('id')!r} is missing required 'pair_id'.")
            if pid not in by_pair:
                by_pair[pid] = []
                pair_order.append(pid)
            by_pair[pid].append(rec)
        complete_pairs: List[List[dict]] = []
        for pid in pair_order:
            items = by_pair[pid]
            if len(items) != 2:
                continue
            if items[0].get("image") == items[1].get("image"):
                raise ValueError(f"VQAv2 pair {pid!r} must have two distinct images.")
            ga, gb = _majority_pair_answer(items[0]), _majority_pair_answer(items[1])
            if not ga or not gb or ga == gb:
                continue
            items[0]["pair_answer"] = ga
            items[1]["pair_answer"] = gb
            complete_pairs.append(items)
        if limit > 0:
            if limit % 2 != 0:
                raise ValueError("vqav2_pairs requires an even --limit to preserve complementary pairs.")
            target_pairs = limit // 2
            if len(complete_pairs) < target_pairs:
                raise ValueError(
                    f"Requested {target_pairs} complete VQAv2 pairs (--limit={limit}), "
                    f"but only {len(complete_pairs)} eligible different-answer pairs are available."
                )
            complete_pairs = _stratified_limit(
                complete_pairs, target_pairs, lambda p: p[0].get("answer_type")
            )
        records = [rec for pair in complete_pairs for rec in pair]
    elif dataset == "chartqa" and limit > 0:
        records = _stratified_limit(records, limit, lambda r: r.get("subset"))
    elif limit > 0:
        records = records[:limit]

    fp = fingerprint_records(records)
    info = {"dataset": dataset, "n_records": len(records), "fingerprint": fp}
    return records, info, fp


def extract_query_rows(
    token_ids: Sequence[int],
    vis_end: int,
    stop: int,
    tokenizer,
    suffix_token_lists: Sequence[Sequence[int]],
    max_rows: int = 32,
    *,
    trim_whitespace: bool = True,
) -> List[int]:
    """Identify clean user-question token positions excluding trailing formatting suffixes.

    Strips matching suffix sequences (handling BPE newline boundary merges cleanly by also
    matching suffix encodings without leading whitespace) and uniformly strides to at most
    `max_rows` positions.
    """
    ids = list(token_ids)
    start = int(vis_end)
    end = int(stop)

    for suffix in suffix_token_lists:
        m = len(suffix)
        if 0 < m < end - start and ids[end - m : end] == list(suffix):
            end -= m
            break

    while trim_whitespace and start < end and not tokenizer.decode([ids[start]], skip_special_tokens=False).strip():
        start += 1
    while trim_whitespace and end > start and not tokenizer.decode([ids[end - 1]], skip_special_tokens=False).strip():
        end -= 1

    n = end - start
    if n <= 0:
        return [max(0, end - 1)]
    if n <= max_rows:
        return list(range(start, end))
    return [start + (2 * i + 1) * n // (2 * max_rows) for i in range(max_rows)]
