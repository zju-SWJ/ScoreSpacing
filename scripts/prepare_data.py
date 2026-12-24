#!/usr/bin/env python3
"""Prepare official image VQA benchmarks in the unified `<output-dir>/<dataset>/meta.json` format.

Supported datasets:
  - chartqa     : HuggingFaceM4/ChartQA test split (2,500 queries: 1,250 human + 1,250 augmented)
  - docvqa      : lmms-lab/DocVQA validation split (5,349 queries)
  - vqav2_pairs : Stratified complementary pairs from official VQAv2 val2014 JSONs (default 2,000 pairs / 4,000 queries)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sys
import urllib.request
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorespacing.data import fingerprint_ids, fingerprint_records, load_records
from scorespacing.metrics import norm_vqa_answer


def _save_png(task: tuple[Image.Image, Path]) -> None:
    img, path = task
    if path.is_file() and path.stat().st_size > 100:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    (img if img.mode == "RGB" else img.convert("RGB")).save(tmp, format="PNG")
    tmp.replace(path)


def _write_meta(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".meta.tmp")
    tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def prepare_chartqa(out_dir: Path) -> None:
    from datasets import load_dataset

    ds_dir = out_dir / "chartqa"
    ds = load_dataset("HuggingFaceM4/ChartQA", split="test")
    records: list[dict] = []
    tasks: list[tuple[Image.Image, Path]] = []
    for idx, ex in enumerate(ds):
        sub = "human" if ex.get("human_or_machine", 0) == 0 else "augmented"
        rel_img = f"images/{idx:05d}.png"
        tasks.append((ex["image"], ds_dir / rel_img))
        lbl = ex["label"]
        answers = [str(a).strip() for a in (lbl if isinstance(lbl, list) else [lbl]) if str(a).strip()]
        records.append({
            "id": f"chartqa_{idx}",
            "image": rel_img,
            "question": ex["query"],
            "answers": answers,
            "subset": sub,
        })
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_save_png, tasks))
    _write_meta(ds_dir / "meta.json", records)
    print(f"[PREP] chartqa: {len(records)} queries, fp={fingerprint_ids([r['id'] for r in records])}")


def prepare_docvqa(out_dir: Path) -> None:
    from datasets import load_dataset

    ds_dir = out_dir / "docvqa"
    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
    records: list[dict] = []
    batch = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k, ex in enumerate(ds):
            rel_img = f"images/{k:05d}.png"
            batch.append(pool.submit(_save_png, (ex["image"], ds_dir / rel_img)))
            if len(batch) >= 64:
                for fut in batch:
                    fut.result()
                batch.clear()
            ans = ex["answers"]
            if isinstance(ans, str):
                ans = [ans]
            answers = [str(a).strip() for a in ans if str(a).strip()]
            qid = ex.get("questionId", k)
            records.append({
                "id": f"docvqa_{qid}",
                "image": rel_img,
                "question": ex["question"],
                "answers": answers,
            })
        for fut in batch:
            fut.result()
    _write_meta(ds_dir / "meta.json", records)
    print(f"[PREP] docvqa: {len(records)} queries, fp={fingerprint_ids([r['id'] for r in records])}")


def filter_vqav2_complementary_pairs(
    raw_pairs: list[list[int]],
    q_map: dict[int, dict],
    a_map: dict[int, dict],
    *,
    num_pairs: int = 2000,
    seed: int = 42,
    min_agreement: int = 7,
) -> list[tuple[int, int, str]]:
    """Select stratified VQAv2 complementary pairs with distinct images & verified differing majority answers."""
    buckets: dict[str, list[tuple[int, int]]] = {"other": [], "number": [], "yes/no": []}
    seen_edges: set[tuple[int, int]] = set()
    for q1, q2 in raw_pairs:
        edge = (min(q1, q2), max(q1, q2))
        if edge in seen_edges or q1 == q2:
            continue
        if q1 not in q_map or q2 not in q_map or q1 not in a_map or q2 not in a_map:
            continue
        if q_map[q1]["image_id"] == q_map[q2]["image_id"]:
            continue
        if " ".join(q_map[q1]["question"].split()) != " ".join(q_map[q2]["question"].split()):
            continue
        a1, a2 = a_map[q1], a_map[q2]
        m1 = a1["multiple_choice_answer"].strip().lower()
        m2 = a2["multiple_choice_answer"].strip().lower()
        n1, n2 = norm_vqa_answer(m1), norm_vqa_answer(m2)
        if not n1 or not n2 or m1 == m2 or n1 == n2:
            continue
        if len(a1["answers"]) != 10 or len(a2["answers"]) != 10:
            continue
        if any(not x["answer"].strip() for x in a1["answers"] + a2["answers"]):
            continue
        c1 = sum(1 for x in a1["answers"] if x["answer"].strip().lower() == m1)
        c2 = sum(1 for x in a2["answers"] if x["answer"].strip().lower() == m2)
        if c1 < min_agreement or c2 < min_agreement:
            continue
        atype = a1["answer_type"]
        if atype in buckets:
            seen_edges.add(edge)
            buckets[atype].append((q1, q2))

    targets = {
        "other": int(round(num_pairs * 0.40)),
        "number": int(round(num_pairs * 0.30)),
        "yes/no": num_pairs - int(round(num_pairs * 0.40)) - int(round(num_pairs * 0.30)),
    }
    rng = random.Random(seed)
    chosen: list[tuple[int, int, str]] = []
    used_qids: set[int] = set()
    for atype in ("other", "number", "yes/no"):
        rng.shuffle(buckets[atype])
        added = 0
        for q1, q2 in buckets[atype]:
            if added >= targets[atype]:
                break
            if q1 in used_qids or q2 in used_qids:
                continue
            chosen.append((q1, q2, atype))
            used_qids.update((q1, q2))
            added += 1
    return chosen


DEFAULT_LOCKED_VQAV2_PAIRS = ROOT / "configs" / "vqav2_pairs_2000.json"


def _is_valid_image_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 1000:
        return False
    try:
        with Image.open(path) as im:
            im.load()
            im.convert("RGB")
        return True
    except Exception:
        return False


def _populate_coco_images(
    img_ids: set[int],
    img_dir: Path,
    coco_dir: Path | None,
    download_missing: bool,
) -> set[int]:
    img_dir.mkdir(parents=True, exist_ok=True)
    ok: set[int] = set()
    missing: list[int] = []
    for iid in sorted(img_ids):
        dst = img_dir / f"COCO_val2014_{iid:012d}.jpg"
        if _is_valid_image_file(dst):
            ok.add(iid)
            continue
        if dst.exists():
            dst.unlink(missing_ok=True)
        if coco_dir is not None:
            for cand in (
                coco_dir / f"COCO_val2014_{iid:012d}.jpg",
                coco_dir / "val2014" / f"COCO_val2014_{iid:012d}.jpg",
                coco_dir / "val2017" / f"{iid:012d}.jpg",
                coco_dir / "train2017" / f"{iid:012d}.jpg",
            ):
                if _is_valid_image_file(cand):
                    tmp = dst.with_suffix(".jpg.tmp")
                    shutil.copy2(cand, tmp)
                    tmp.replace(dst)
                    ok.add(iid)
                    break
            else:
                missing.append(iid)
        else:
            missing.append(iid)

    if missing and coco_dir is not None:
        need = {f"{iid:012d}.jpg": iid for iid in missing}
        for zname, prefix in (("val2014.zip", "val2014/"), ("val2017.zip", "val2017/"), ("train2017.zip", "train2017/")):
            zpath = coco_dir / zname
            if not zpath.is_file() or not need:
                continue
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                for fname, iid in list(need.items()):
                    member = prefix + (f"COCO_val2014_{fname}" if "2014" in zname else fname)
                    if member in names:
                        dst = img_dir / f"COCO_val2014_{iid:012d}.jpg"
                        tmp = dst.with_suffix(".jpg.tmp")
                        tmp.write_bytes(zf.read(member))
                        if _is_valid_image_file(tmp):
                            tmp.replace(dst)
                            ok.add(iid)
                            need.pop(fname, None)
                        else:
                            tmp.unlink(missing_ok=True)
        missing = list(need.values())

    if missing and download_missing:
        def _dl(iid: int) -> tuple[int, bool]:
            dst = img_dir / f"COCO_val2014_{iid:012d}.jpg"
            tmp = dst.with_suffix(".jpg.tmp")
            url = f"https://images.cocodataset.org/val2014/COCO_val2014_{iid:012d}.jpg"
            try:
                urllib.request.urlretrieve(url, tmp)
                if not _is_valid_image_file(tmp):
                    tmp.unlink(missing_ok=True)
                    return iid, False
                tmp.replace(dst)
                return iid, True
            except Exception:
                tmp.unlink(missing_ok=True)
                return iid, False

        with ThreadPoolExecutor(max_workers=16) as pool:
            for iid, good in pool.map(_dl, missing):
                if good:
                    ok.add(iid)
    return ok


def load_locked_vqav2_pairs(
    pairs_file: Path,
    q_map: dict[int, dict],
    a_map: dict[int, dict],
) -> list[tuple[int, int, str]]:
    """Load exact locked paper VQAv2 complementary (q1, q2, answer_type) list and verify against raw VQAv2 JSONs."""
    if not pairs_file.is_file():
        raise FileNotFoundError(
            f"Locked VQAv2 pairs file not found: {pairs_file}. "
            "Pass a valid --vqav2-pairs-file or pass --resample-vqav2 explicitly to sample fresh pairs."
        )
    payload = json.loads(pairs_file.read_text(encoding="utf-8"))
    expected_n = int(payload["num_pairs"]) if isinstance(payload, dict) and "num_pairs" in payload else None
    raw_list = payload["pairs"] if isinstance(payload, dict) else payload
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"Locked VQAv2 pairs file {pairs_file} contains no pairs.")
    if expected_n is not None and len(raw_list) != expected_n:
        raise ValueError(
            f"Locked VQAv2 pairs file {pairs_file} declares num_pairs={expected_n}, but contains {len(raw_list)} entries."
        )
    chosen: list[tuple[int, int, str]] = []
    missing_qids: list[int] = []
    for item in raw_list:
        q1, q2, atype = int(item[0]), int(item[1]), str(item[2])
        if q1 not in q_map or q1 not in a_map:
            missing_qids.append(q1)
            continue
        if q2 not in q_map or q2 not in a_map:
            missing_qids.append(q2)
            continue
        chosen.append((q1, q2, atype))
    if missing_qids:
        raise RuntimeError(
            f"Locked VQAv2 pairs file {pairs_file} references {len(missing_qids)} question_ids missing from "
            f"--vqav2-raw-dir (first 5: {missing_qids[:5]})."
        )
    return chosen


def prepare_vqav2_pairs(
    out_dir: Path,
    *,
    vqav2_raw_dir: Path | None,
    coco_dir: Path | None,
    num_pairs: int = 2000,
    seed: int = 42,
    download_coco: bool = False,
    locked_pairs_file: Path | None = DEFAULT_LOCKED_VQAV2_PAIRS,
    resample: bool = False,
) -> None:
    if vqav2_raw_dir is None or not vqav2_raw_dir.is_dir():
        raise FileNotFoundError(
            "vqav2_pairs requires --vqav2-raw-dir containing official VQAv2 val2014 JSONs "
            "(*OpenEnded*.json and *annotations*.json)."
        )
    try:
        q_file = next(vqav2_raw_dir.glob("*OpenEnded*.json"))
        a_file = next(vqav2_raw_dir.glob("*annotations*.json"))
    except StopIteration as exc:
        raise FileNotFoundError(f"Missing official VQAv2 val2014 JSON files under {vqav2_raw_dir}") from exc

    q_map = {q["question_id"]: q for q in json.loads(q_file.read_text(encoding="utf-8"))["questions"]}
    a_map = {a["question_id"]: a for a in json.loads(a_file.read_text(encoding="utf-8"))["annotations"]}
    if not resample:
        if locked_pairs_file is None:
            raise ValueError("locked_pairs_file is required unless resample=True is explicitly set.")
        chosen = load_locked_vqav2_pairs(locked_pairs_file, q_map, a_map)
        expected_pairs = len(chosen)
    else:
        try:
            pairs_file = next(vqav2_raw_dir.glob("*complementary_pairs*.json"))
        except StopIteration as exc:
            raise FileNotFoundError(f"Missing *complementary_pairs*.json under {vqav2_raw_dir}") from exc
        pairs = json.loads(pairs_file.read_text(encoding="utf-8"))
        chosen = filter_vqav2_complementary_pairs(pairs, q_map, a_map, num_pairs=num_pairs, seed=seed)
        expected_pairs = num_pairs
    if len(chosen) < expected_pairs:
        raise RuntimeError(
            f"Only {len(chosen)} valid VQAv2 complementary pairs found under {vqav2_raw_dir} "
            f"(requested {expected_pairs})."
        )

    ds_dir = out_dir / "vqav2_pairs"
    img_dir = ds_dir / "images"
    img_ids = {q_map[q]["image_id"] for q1, q2, _ in chosen for q in (q1, q2)}
    ok_imgs = _populate_coco_images(img_ids, img_dir, coco_dir, download_missing=download_coco)
    missing_imgs = sorted(img_ids - ok_imgs)
    if missing_imgs:
        raise RuntimeError(
            f"Missing {len(missing_imgs)}/{len(img_ids)} required COCO val2014 images for VQAv2 pairs "
            f"(first 5 IDs: {missing_imgs[:5]}). Pass --coco-dir pointing to COCO val2014 images/zips "
            "or pass --download-coco."
        )

    records: list[dict] = []
    for pid, (q1, q2, atype) in enumerate(chosen):
        pair_id = f"pair_{pid:04d}"
        for side, qid in (("A", q1), ("B", q2)):
            iid = q_map[qid]["image_id"]
            ann = a_map[qid]
            records.append({
                "id": f"vqav2_p{pid:04d}_{side}",
                "pair_id": pair_id,
                "answer_type": atype,
                "question_id": qid,
                "image_id": iid,
                "image": f"images/COCO_val2014_{iid:012d}.jpg",
                "question": q_map[qid]["question"],
                "answers": [x["answer"].strip().lower() for x in ann["answers"]],
                "majority_answer": ann["multiple_choice_answer"].strip().lower(),
            })
    _write_meta(ds_dir / "meta.json", records)
    print(f"[PREP] vqav2_pairs: {len(records) // 2} pairs ({len(records)} queries), fp={fingerprint_records(records)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare official image VQA benchmarks for ScoreSpacing.")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["chartqa", "docvqa"],
        choices=("chartqa", "docvqa", "vqav2_pairs"),
    )
    ap.add_argument("--output-dir", type=Path, default=Path("./data"))
    ap.add_argument("--vqav2-raw-dir", type=Path, default=None, help="Directory with official VQAv2 val2014 JSON files.")
    ap.add_argument("--coco-dir", type=Path, default=None, help="Directory with COCO val2014/2017 images or zip archives.")
    ap.add_argument(
        "--vqav2-pairs-file",
        type=Path,
        default=DEFAULT_LOCKED_VQAV2_PAIRS,
        help="Locked paper VQAv2 complementary (q1, q2, answer_type) JSON (default: configs/vqav2_pairs_2000.json).",
    )
    ap.add_argument(
        "--resample-vqav2",
        action="store_true",
        help="Resample fresh VQAv2 complementary pairs from --vqav2-raw-dir instead of using --vqav2-pairs-file.",
    )
    ap.add_argument("--num-pairs", type=int, default=2000, help="Number of stratified VQAv2 complementary pairs when --resample-vqav2 is set.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--download-coco", action="store_true", help="Download missing COCO val2014 images over HTTPS.")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        if ds == "chartqa":
            prepare_chartqa(args.output_dir)
        elif ds == "docvqa":
            prepare_docvqa(args.output_dir)
        elif ds == "vqav2_pairs":
            prepare_vqav2_pairs(
                args.output_dir,
                vqav2_raw_dir=args.vqav2_raw_dir,
                coco_dir=args.coco_dir,
                num_pairs=args.num_pairs,
                seed=args.seed,
                download_coco=args.download_coco,
                locked_pairs_file=args.vqav2_pairs_file,
                resample=args.resample_vqav2,
            )

    if not args.skip_verify:
        for ds in args.datasets:
            meta_file = args.output_dir / ds / "meta.json"
            written_count = len(json.loads(meta_file.read_text(encoding="utf-8")))
            recs, info, _ = load_records(args.output_dir, ds, limit=0)
            if not recs or len(recs) != written_count:
                raise RuntimeError(
                    f"Prepared dataset {ds!r} under {args.output_dir} failed verification: "
                    f"load_records returned {len(recs)} valid records out of {written_count} written."
                )
            print(f"[VERIFIED] {ds}: n={len(recs)} info={info}")


if __name__ == "__main__":
    main()
