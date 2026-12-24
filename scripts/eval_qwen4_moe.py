#!/usr/bin/env python3
"""Compare score mappings and pruning rules on Qwen4-MoE hybrid VLMs (direct answers)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import time
from typing import Any, Iterator

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorespacing.backbones.qwen4_moe import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_QWEN4_MODEL_ID,
    QWEN4_CORE_METHODS,
    QWEN4_L0_METHODS,
    QWEN4_SUPPORTED_METHODS,
    Qwen4MoePruner,
    build_qwen4_inputs,
    decode_qwen4_answer,
    detect_first_full_attn_layer,
    get_layer_types,
    load_qwen4_model,
    locate_text_backbone,
)
from scorespacing.calibrate import fit_power_law
from scorespacing.data import build_prompt, load_records, records_digest
from scorespacing.spacing import retained_indices
from scorespacing.metrics import (
    eval_chartqa_relaxed,
    eval_docvqa_anls,
    eval_vqav2_single,
    summarize_vqav2_pairs,
)
from scorespacing.provenance import (
    assert_same_hardware_provenance,
    check_directory_hardware_consistency,
    collect_hardware_provenance,
    code_sha256,
    record_hardware_override,
    resolve_model_attn_impl,
)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _score_record(dataset: str, pred: str, answers: list[str]) -> float:
    if dataset == "chartqa":
        return eval_chartqa_relaxed(pred, answers)
    if dataset == "docvqa":
        return eval_docvqa_anls(pred, answers)
    if dataset == "vqav2_pairs":
        return eval_vqav2_single(pred, answers)
    raise ValueError(f"Unsupported dataset: {dataset!r}")


def run_inspect(model: torch.nn.Module, processor: Any, data_dir: Path, dataset: str) -> None:
    llm = locate_text_backbone(model)
    lt = get_layer_types(llm)
    first_full = detect_first_full_attn_layer(llm)
    print(f"Model={type(model).__name__} layers={len(llm.layers)} first_qsa_layer={first_full}")
    print(f"layer_types={lt}")
    records, _, _ = load_records(data_dir, dataset, limit=(2 if dataset == "vqav2_pairs" else 1))
    rec = records[0]
    device = next(model.parameters()).device
    inputs = build_qwen4_inputs(processor, rec["image"], build_prompt(dataset, rec["question"]), device)
    pruner = Qwen4MoePruner(model, processor)
    vis_cols, q_rows = pruner.set_layout_from_input_ids(inputs["input_ids"])
    tok = getattr(processor, "tokenizer", processor)
    q_decoded = tok.decode([inputs["input_ids"][0, i].item() for i in q_rows], skip_special_tokens=False)
    print(f"Sample N_vis={len(vis_cols)} seq_len={inputs['input_ids'].shape[1]} query_rows={len(q_rows)} text={q_decoded!r}")
    pruner.remove_hooks()


def run_verify(
    model: torch.nn.Module,
    processor: Any,
    data_dir: Path,
    dataset: str,
    prune_layer: int | None,
    use_dpp_graph: bool,
) -> None:
    records, _, _ = load_records(data_dir, dataset, limit=(4 if dataset == "vqav2_pairs" else 3))
    device = next(model.parameters()).device
    tok = getattr(processor, "tokenizer", processor)

    refs = []
    for rec in records:
        inputs = build_qwen4_inputs(processor, rec["image"], build_prompt(dataset, rec["question"]), device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        refs.append(out)

    pruner = Qwen4MoePruner(model, processor, prune_layer=prune_layer, use_dpp_graph=use_dpp_graph)
    pruner.configure("dpp_midrank", 1.0)
    for rec, ref_ids in zip(records, refs):
        inputs = build_qwen4_inputs(processor, rec["image"], build_prompt(dataset, rec["question"]), device)
        pruner.set_layout_from_input_ids(inputs["input_ids"])
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        if not torch.equal(out, ref_ids):
            raise RuntimeError(f"100%-retention hook parity failed on {rec['id']}.")
    print(f"[VERIFY] 100%-retention hook parity PASSED ({len(records)}/{len(records)} exact token match).")

    rec0 = records[0]
    inputs0 = build_qwen4_inputs(processor, rec0["image"], build_prompt(dataset, rec0["question"]), device)
    prompt_len = int(inputs0["input_ids"].shape[1])
    for m in QWEN4_SUPPORTED_METHODS:
        if m == "full":
            continue
        pruner.configure(m, 0.25)
        vis_cols, _ = pruner.set_layout_from_input_ids(inputs0["input_ids"])
        with torch.inference_mode():
            out = model.generate(**inputs0, max_new_tokens=24, do_sample=False)
        ans, _ = decode_qwen4_answer(tok, out, prompt_len)
        st = dict(pruner.last_stats)
        exp_k = max(1, min(len(vis_cols), round(len(vis_cols) * 0.25)))
        if st.get("n_vis_kept") != exp_k:
            raise RuntimeError(f"[{m}] Budget mismatch: kept={st.get('n_vis_kept')} vs expected={exp_k}")
        print(f"[VERIFY][{m:18s}] kept={st['n_vis_kept']}/{st['n_vis_orig']} prune={st.get('prune_ms', 0.0):.2f}ms pred={ans!r}")
    pruner.remove_hooks()


def _build_qwen4_eval_tag(
    method: str,
    ratio: float,
    *,
    model_id: str = DEFAULT_QWEN4_MODEL_ID,
    subset: str | None = None,
    limit: int = 0,
    max_new_tokens: int = 24,
) -> str:
    """Build a collision-free checkpoint tag for Qwen4-MoE evaluation."""
    tag = f"{method}_r{int(round(ratio * 1000)):04d}" if method != "full" else "full"
    if model_id != DEFAULT_QWEN4_MODEL_ID:
        m_sha = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8]
        tag += f"_m-{m_sha}"
    if subset is not None:
        tag += f"_sub-{subset}"
    if limit > 0:
        tag += f"_lim{limit}"
    if max_new_tokens != 24:
        tag += f"_tok{max_new_tokens}"
    return tag


def _open_and_resume_qwen4_jsonl(
    ckpt_path: Path,
    expected_cfg: dict[str, Any],
    expected_recs: list[dict[str, Any]],
    *,
    allow_cross_gpu: bool = False,
) -> list[dict[str, Any]]:
    """Config-verified, sample-ID-verified, anti-laundering crash-safe JSONL checkpoint loader.

    - Line 1 holds the protocol & hardware header (`expected_cfg`).
    - Rejects any non-hardware protocol mismatch (`subset`, `model_id`, `max_new_tokens`,
      `data_fingerprint`, etc.) and any sample `id` / `pair_id` mismatch or extra row.
    - Only truncates an incomplete trailing EOF line (missing newline); raises on malformed
      complete middle lines.
    - Immediately persists `cross_gpu_override=True` and `hardware_history` into line 1 on disk
      before returning so an interrupted mixed-GPU run can never be silently laundered.
    """
    meta_keys = ("hardware", "hardware_history", "cross_gpu_override")
    if not ckpt_path.exists():
        tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write((json.dumps(expected_cfg, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp.replace(ckpt_path)

    rows: list[dict[str, Any]] = []
    need_header_persist = False
    updated_header: dict[str, Any] | None = None
    with ckpt_path.open("r+b") as f:
        header = f.readline()
        if not header or not header.endswith(b"\n"):
            raise ValueError(f"Corrupt checkpoint header at {ckpt_path}")
        existing_cfg = json.loads(header.decode("utf-8"))
        if not isinstance(existing_cfg, dict) or "config" not in existing_cfg:
            raise ValueError(f"Corrupt or legacy checkpoint header missing 'config' at {ckpt_path}")
        existing_non_hw = {k: v for k, v in existing_cfg.items() if k not in meta_keys}
        expected_non_hw = {k: v for k, v in expected_cfg.items() if k not in meta_keys}
        if existing_non_hw != expected_non_hw:
            raise ValueError(
                f"Checkpoint protocol mismatch at {ckpt_path} "
                f"(existing={existing_non_hw!r} vs expected={expected_non_hw!r}); "
                "use a fresh --output-dir or matching flags."
            )
        mismatches = assert_same_hardware_provenance(
            existing_cfg.get("hardware"),
            expected_cfg.get("hardware"),
            allow_cross_gpu=allow_cross_gpu,
            context=f"resume {ckpt_path.name}",
        )
        is_mixed = record_hardware_override(
            expected_cfg,
            existing_cfg,
            expected_cfg.get("hardware"),
            mismatches,
            allow_cross_gpu=allow_cross_gpu,
            context=f"resume {ckpt_path.name}",
        )
        if is_mixed:
            updated_header = {
                **existing_cfg,
                "hardware_history": list(expected_cfg.get("hardware_history", [])),
                "cross_gpu_override": True,
            }
            if expected_cfg.get("hardware") is not None:
                updated_header["hardware"] = expected_cfg["hardware"]
            if updated_header != existing_cfg:
                need_header_persist = True
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(pos)
                break
            try:
                row = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed complete JSONL row at line {len(rows) + 2} in {ckpt_path}") from exc
            idx = len(rows)
            if idx >= len(expected_recs):
                raise ValueError(
                    f"Checkpoint has extra row {idx + 1} beyond expected {len(expected_recs)} in {ckpt_path}"
                )
            exp = expected_recs[idx]
            if row.get("id") != exp["id"] or row.get("pair_id") != exp.get("pair_id"):
                raise ValueError(
                    f"Checkpoint sample mismatch at row {idx} in {ckpt_path}: "
                    f"got id={row.get('id')!r}/pair_id={row.get('pair_id')!r}, "
                    f"expected id={exp['id']!r}/pair_id={exp.get('pair_id')!r}"
                )
            rows.append(row)

    if need_header_persist and updated_header is not None:
        tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write((json.dumps(updated_header, ensure_ascii=False) + "\n").encode("utf-8"))
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp.replace(ckpt_path)

    return rows


@contextmanager
def _checkpoint_lock(ckpt_path: Path, *, blocking: bool = False) -> Iterator[None]:
    """Acquire an exclusive advisory file lock to prevent concurrent checkpoint/summary corruption."""
    lock_path = ckpt_path.with_suffix(ckpt_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        try:
            fcntl.flock(lock_f.fileno(), flags)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another process already holds the lock for checkpoint {ckpt_path.name} ({lock_path}). "
                "Do not run concurrent writers on the same checkpoint/output directory."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _resolve_model_revision(model: torch.nn.Module, model_id: str) -> str | None:
    """Resolve model commit hash (HF Hub) or local checkpoint directory mtime fingerprint."""
    cfg = getattr(model, "config", None)
    commit = getattr(cfg, "_commit_hash", None)
    if commit:
        return str(commit)
    p = Path(model_id)
    if p.is_dir():
        sig = [
            (f.name, int(f.stat().st_size), int(f.stat().st_mtime_ns))
            for f in sorted(p.iterdir())
            if f.is_file() and (f.suffix in {".json", ".safetensors", ".bin"} or f.name.startswith("model"))
        ]
        if sig:
            return hashlib.sha256(json.dumps(sig).encode("utf-8")).hexdigest()[:16]
    return None


def _update_qwen4_summary_locked(
    summary_path: Path,
    expected_protocol: dict[str, Any],
    hardware: dict[str, Any],
    ds: str,
    tag: str,
    agg: dict[str, Any],
    *,
    data_digest: str | None = None,
    ckpt_cfg: dict[str, Any] | None = None,
    allow_cross_gpu: bool = False,
) -> dict[str, Any]:
    """Safely read, validate, merge, and atomically write `eval_summary.json` under an exclusive lock."""
    with _checkpoint_lock(summary_path, blocking=True):
        summary = _load_or_init_qwen4_summary(
            summary_path, expected_protocol, hardware, allow_cross_gpu=allow_cross_gpu
        )
        if data_digest is not None:
            digests = summary.setdefault("data_digests", {})
            prev_digest = digests.get(ds)
            if prev_digest is not None and prev_digest != data_digest:
                raise ValueError(
                    f"Refusing to mix changed dataset content for {ds!r} into {summary_path.name}: "
                    f"existing digest={prev_digest!r} vs current={data_digest!r}."
                )
            digests[ds] = data_digest
        if ckpt_cfg and ckpt_cfg.get("cross_gpu_override"):
            record_hardware_override(
                summary,
                ckpt_cfg,
                hardware,
                [],
                allow_cross_gpu=allow_cross_gpu,
                context=f"{ds}/{tag}",
            )
        summary.setdefault("results", {}).setdefault(ds, {})[tag] = agg
        _write_json_atomic(summary_path, summary)
        return summary


def _build_qwen4_expected_cfg(
    *,
    model_id: str,
    model_revision: str | None,
    dataset: str,
    method: str,
    keep_ratio: float,
    default_prune_layer: int,
    use_cuda_graph: bool,
    max_new_tokens: int,
    min_pixels: int,
    max_pixels: int,
    subset: str | None,
    limit: int,
    data_digest: str,
    hardware: dict[str, Any],
) -> dict[str, Any]:
    """Build the expected checkpoint metadata dict (recording L0 for L0 methods like DivPrune)."""
    eff_prune_layer = 0 if method in QWEN4_L0_METHODS else int(default_prune_layer)
    return {
        "config": {
            "model_id": model_id,
            "model_revision": model_revision,
            "dataset": dataset,
            "method": method,
            "keep_ratio": float(keep_ratio),
            "prune_layer": eff_prune_layer,
            "use_cuda_graph": bool(use_cuda_graph),
            "enable_thinking": False,
            "max_new_tokens": int(max_new_tokens),
            "min_pixels": int(min_pixels),
            "max_pixels": int(max_pixels),
            "subset": subset,
            "limit": int(limit),
            "data_digest": data_digest,
        },
        "hardware": hardware,
    }


def _load_or_init_qwen4_summary(
    summary_path: Path,
    expected_protocol: dict[str, Any],
    hardware: dict[str, Any],
    *,
    allow_cross_gpu: bool = False,
) -> dict[str, Any]:
    """Load existing `eval_summary.json` with strict protocol & hardware checks, or create a new one."""
    if not summary_path.is_file():
        return {**expected_protocol, "hardware": hardware, "results": {}}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key, exp_val in expected_protocol.items():
        if summary.get(key) != exp_val:
            raise ValueError(
                f"Refusing to mix incompatible Qwen4 evaluation protocol into {summary_path.name}: "
                f"{key!r} existing={summary.get(key)!r} vs expected={exp_val!r}. Use a separate --output-dir."
            )
    mismatches = assert_same_hardware_provenance(
        summary.get("hardware"),
        hardware,
        allow_cross_gpu=allow_cross_gpu,
        context=summary_path.name,
    )
    record_hardware_override(
        summary, summary, hardware, mismatches, allow_cross_gpu=allow_cross_gpu, context=summary_path.name
    )
    return summary


def run_eval(args: argparse.Namespace, model: torch.nn.Module, processor: Any) -> None:
    device = next(model.parameters()).device
    tok = getattr(processor, "tokenizer", processor)
    pruner = Qwen4MoePruner(
        model, processor, prune_layer=args.prune_layer, use_dpp_graph=args.use_cuda_graph
    )
    pruner.save_indices = args.save_indices
    resolved_attn = resolve_model_attn_impl(model) or args.attn_impl
    hardware = collect_hardware_provenance(device, dtype=args.dtype, attn_impl=resolved_attn)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.json", "*.jsonl"):
        check_directory_hardware_consistency(
            args.output_dir, hardware, glob_pattern=pattern, allow_cross_gpu=args.allow_cross_gpu
        )

    summary_path = args.output_dir / "eval_summary.json"
    model_rev = _resolve_model_revision(model, args.model_id)
    summary_protocol = {
        "code_sha256": code_sha256(__file__),
        "model_id": args.model_id,
        "model_revision": model_rev,
        "prune_layer": int(pruner.default_prune_layer),
        "enable_thinking": False,
        "max_new_tokens": int(args.max_new_tokens),
        "subset": args.subset,
        "limit": int(args.limit),
        "min_pixels": int(args.min_pixels),
        "max_pixels": int(args.max_pixels),
    }
    with _checkpoint_lock(summary_path, blocking=True):
        _load_or_init_qwen4_summary(
            summary_path, summary_protocol, hardware, allow_cross_gpu=args.allow_cross_gpu
        )

    try:
        for ds in args.datasets:
            records, ds_info, _ = load_records(args.data_dir, ds, limit=args.limit)
            if args.subset is not None:
                records = [r for r in records if r.get("subset") == args.subset]
                if not records:
                    raise ValueError(f"No records matched --subset={args.subset!r} in dataset {ds}.")
            sub_fp = records_digest(records)

            run_specs = []
            for m in args.methods:
                if m == "full":
                    run_specs.append(("full", 1.0))
                else:
                    for r in args.keep_ratios:
                        run_specs.append((m, r))

            for method, ratio in run_specs:
                tag = _build_qwen4_eval_tag(
                    method,
                    ratio,
                    model_id=args.model_id,
                    subset=args.subset,
                    limit=args.limit,
                    max_new_tokens=int(args.max_new_tokens),
                )
                ckpt_path = args.output_dir / f"{ds}__{tag}.jsonl"
                expected_cfg = _build_qwen4_expected_cfg(
                    model_id=args.model_id,
                    model_revision=model_rev,
                    dataset=ds,
                    method=method,
                    keep_ratio=float(ratio),
                    default_prune_layer=int(pruner.default_prune_layer),
                    use_cuda_graph=bool(args.use_cuda_graph),
                    max_new_tokens=int(args.max_new_tokens),
                    min_pixels=int(args.min_pixels),
                    max_pixels=int(args.max_pixels),
                    subset=args.subset,
                    limit=int(args.limit),
                    data_digest=sub_fp,
                    hardware=hardware,
                )
                expected_cfg["config"]["code_sha256"] = summary_protocol["code_sha256"]
                if args.save_indices:
                    expected_cfg["config"]["save_indices"] = True
                with _checkpoint_lock(ckpt_path):
                    done_rows = _open_and_resume_qwen4_jsonl(
                        ckpt_path,
                        expected_cfg,
                        records,
                        allow_cross_gpu=args.allow_cross_gpu,
                    )

                    if len(done_rows) < len(records):
                        pruner.configure(method, ratio)
                        with ckpt_path.open("a", encoding="utf-8") as f:
                            for rec in tqdm(
                                records[len(done_rows) :],
                                desc=f"{ds}/{tag}",
                                initial=len(done_rows),
                                total=len(records),
                            ):
                                inputs = build_qwen4_inputs(
                                    processor,
                                    rec["image"],
                                    build_prompt(ds, rec["question"]),
                                    device,
                                )
                                prompt_len = int(inputs["input_ids"].shape[1])
                                vis_cols, _ = pruner.set_layout_from_input_ids(inputs["input_ids"])
                                if device.type == "cuda":
                                    torch.cuda.synchronize(device)
                                t0 = time.perf_counter()
                                with torch.inference_mode():
                                    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                                if device.type == "cuda":
                                    torch.cuda.synchronize(device)
                                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                                gen_tokens = int(out.shape[1] - prompt_len)
                                pred, had_think = decode_qwen4_answer(
                                    tok, out, prompt_len
                                )
                                row: dict[str, Any] = {
                                    "id": rec["id"],
                                    "pred": pred,
                                    "score": float(_score_record(ds, pred, rec["answers"])),
                                    "elapsed_ms": round(elapsed_ms, 2),
                                    "gen_tokens": gen_tokens,
                                    "truncated": bool(gen_tokens >= args.max_new_tokens),
                                    "prune_ms": round(float(pruner.last_stats.get("prune_ms", 0.0)), 3) if method != "full" else 0.0,
                                    "n_vis_orig": len(vis_cols),
                                    "n_vis_kept": len(vis_cols) if method == "full" else int(pruner.last_stats["n_vis_kept"]),
                                    "dpp_fallbacks": int(pruner.last_stats.get("dpp_fallbacks", 0)) if method != "full" else 0,
                                    "had_think": had_think,
                                }
                                if "attention" in pruner.last_stats:
                                    row["power_law"] = fit_power_law(pruner.last_stats.pop("attention"))
                                if args.save_indices and method != "full":
                                    row["selected"] = retained_indices(pruner.last_stats)
                                if ds == "vqav2_pairs":
                                    row["pair_id"] = rec["pair_id"]
                                    row["pair_answer"] = rec["pair_answer"]
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                                f.flush()
                                done_rows.append(row)

                agg: dict[str, Any] = {
                    "n": len(done_rows),
                    "score_pct": round(mean(r["score"] for r in done_rows) * 100.0, 4) if done_rows else 0.0,
                    "avg_ms": round(mean(r["elapsed_ms"] for r in done_rows), 2) if done_rows else 0.0,
                    "avg_prune_ms": round(mean(r.get("prune_ms", 0.0) for r in done_rows), 3) if done_rows else 0.0,
                    "avg_gen_tokens": round(mean(r.get("gen_tokens", 0) for r in done_rows), 2) if done_rows else 0.0,
                    "trunc_pct": round(mean(int(r.get("truncated", False)) for r in done_rows) * 100.0, 2) if done_rows else 0.0,
                    "dpp_fallbacks": int(sum(r.get("dpp_fallbacks", 0) for r in done_rows)),
                    "data_info": ds_info,
                }
                if ds == "vqav2_pairs":
                    agg["single_image_score_pct"] = agg.pop("score_pct")
                    agg.update(summarize_vqav2_pairs(done_rows))
                _update_qwen4_summary_locked(
                    summary_path,
                    summary_protocol,
                    hardware,
                    ds,
                    tag,
                    agg,
                    data_digest=sub_fp,
                    ckpt_cfg=expected_cfg,
                    allow_cross_gpu=args.allow_cross_gpu,
                )
                print(f"[DONE] {ds}/{tag}: {agg}", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        pruner.remove_hooks()


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compare score mappings on Qwen4-MoE hybrid VLMs (direct answers).")
    ap.add_argument("--mode", choices=("inspect", "verify", "eval"), required=True)
    ap.add_argument("--model-id", default=DEFAULT_QWEN4_MODEL_ID)
    ap.add_argument("--dtype", choices=("auto", "bf16"), default="auto")
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    ap.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("./outputs/qwen4_moe"))
    ap.add_argument("--datasets", nargs="+", default=["chartqa", "docvqa", "vqav2_pairs"])
    ap.add_argument("--methods", nargs="+", default=list(QWEN4_CORE_METHODS))
    ap.add_argument("--keep-ratios", type=float, nargs="+", default=[0.25, 0.125])
    ap.add_argument("--prune-layer", type=int, default=None, help="Default: auto-detect first QSA layer (Layer 3).")
    ap.add_argument("--save-indices", action="store_true", help="Save the retained visual token indices per input.")
    ap.add_argument("--use-cuda-graph", action="store_true", help="Enable FP32 CUDA Graph DPP solver.")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--subset", default=None, help="Optional subset filter (e.g. 'human' on ChartQA).")
    ap.add_argument("--limit", type=int, default=0, help="0 = full split.")
    ap.add_argument("--allow-cross-gpu", action="store_true")
    return ap


def main() -> None:
    ap = _build_arg_parser()
    args = ap.parse_args()

    for m in args.methods:
        if m not in QWEN4_SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method {m!r}; valid choices: {QWEN4_SUPPORTED_METHODS}")
    if args.max_new_tokens <= 0:
        ap.error("--max-new-tokens must be positive")
    if any(not 0 < r <= 1 for r in args.keep_ratios):
        ap.error("--keep-ratios must be in (0, 1]")

    model, processor = load_qwen4_model(
        args.model_id,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    if args.mode == "inspect":
        run_inspect(model, processor, args.data_dir, args.datasets[0])
    elif args.mode == "verify":
        run_verify(model, processor, args.data_dir, args.datasets[0], args.prune_layer, args.use_cuda_graph)
    else:
        run_eval(args, model, processor)


if __name__ == "__main__":
    main()
