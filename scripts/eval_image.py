#!/usr/bin/env python3
"""Unified image benchmark evaluator for ScoreSpacing across heterogeneous MLLM backbones."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorespacing.backbones import METHODS, build_pruner, load_backbone, normalize_method_name, predict_one
from scorespacing.backbones.common import SOURCE_LAYERS, SOURCE_METHODS
from scorespacing.calibrate import canonical_calibration_name, fit_power_law
from scorespacing.data import load_records, records_digest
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

DEFAULT_MODELS = {
    "qwen25_vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3_vl": "Qwen/Qwen3-VL-8B-Instruct",
    "internvl35": "OpenGVLab/InternVL3_5-8B",
    "llava_next": "llava-hf/llama3-llava-next-8b-hf",
}


def _score_record(dataset: str, pred: str, answers: list[str]) -> float:
    if dataset == "chartqa":
        return eval_chartqa_relaxed(pred, answers)
    if dataset == "docvqa":
        return eval_docvqa_anls(pred, answers)
    if dataset == "vqav2_pairs":
        return eval_vqav2_single(pred, answers)
    raise ValueError(f"Unsupported dataset: {dataset!r}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def resolve_revision(model_id: str, requested: str | None) -> tuple[str | None, str]:
    """Return the Hub commit to load and a stable identifier for the output."""
    folder = Path(model_id)
    if folder.is_dir():
        if requested is not None:
            raise ValueError("--revision only applies to Hub models")
        files = []
        has_weights = False
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            if path.suffix in {".safetensors", ".bin"}:
                has_weights = True
                stat = path.stat()
                files.append((path.name, stat.st_size, stat.st_mtime_ns))
            elif path.suffix in {".json", ".py", ".model", ".txt", ".jinja", ".tiktoken"}:
                files.append((path.name, hashlib.sha256(path.read_bytes()).hexdigest()))
        if not has_weights:
            raise ValueError("No local checkpoint weights found")
        return None, "sha256:" + hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()

    from huggingface_hub import hf_hub_download

    # Keep the snapshot path, not the symlink target in the blob cache.
    path = hf_hub_download(model_id, "config.json", revision=requested)
    commit = Path(path).parent.name
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Could not determine an immutable Hub revision")
    return commit, commit


def _model_suffix(backbone: str, model_id: str | None) -> str:
    if not model_id or model_id == DEFAULT_MODELS.get(backbone):
        return ""
    return f"_m-{hashlib.sha256(model_id.encode('utf-8')).hexdigest()[:8]}"


def build_eval_output_tag(
    backbone: str,
    dataset: str,
    method: str,
    ratio: float,
    prune_layer: int,
    *,
    model_id: str | None = None,
    eff_cal: str | None = None,
    eff_alpha: float | None = None,
    use_cuda_graph: bool = False,
    mmr_streaming: bool = False,
    limit: int = 0,
    max_new_tokens: int = 24,
    trace_selection: bool = False,
    score_source: str = "query",
) -> str:
    """Build a collision-free output filename stem for image evaluation runs."""
    tag = f"{backbone}{_model_suffix(backbone, model_id)}_{dataset}_{method}"
    if score_source != "query":
        tag += f"_source-{score_source}"
    if method == "dpp_custom":
        cal_tag = str(eff_cal).replace(":", "-").replace(".", "p")
        tag += f"_cal-{cal_tag}"
    elif method == "mmr_custom":
        cal_tag = str(eff_cal).replace(":", "-").replace(".", "p")
        tag += f"_cal-{cal_tag}_a{repr(float(eff_alpha)).replace('.', 'p')}"
    if use_cuda_graph and ("dpp" in method or method == "cdpruner_l0"):
        tag += "_graph"
    if mmr_streaming and "mmr" in method:
        tag += "_stream"
    tag += f"_r{repr(float(ratio)).removesuffix('.0').replace('.', 'p')}_l{prune_layer}"
    if trace_selection:
        tag += "_trace"
    if limit > 0:
        tag += f"_lim{limit}"
    if max_new_tokens != 24:
        tag += f"_tok{max_new_tokens}"
    return tag


def merge_summary_rows(
    summary_path: Path,
    new_rows: list[dict],
    *,
    hardware: dict | None = None,
    allow_cross_gpu: bool = False,
) -> dict:
    """Merge new summary rows into an existing summary JSON by `tag`, enforcing model, data-content & GPU fairness."""
    merged: dict[str, dict] = {}
    existing_models: set[str] = set()
    existing_fps: set[str] = set()
    existing_digests: set[str] = set()
    summary_meta: dict = {}
    if summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if hardware is not None and (existing.get("hardware") is not None or existing.get("cross_gpu_override")):
            mm = assert_same_hardware_provenance(
                existing.get("hardware"),
                hardware,
                allow_cross_gpu=allow_cross_gpu,
                context=summary_path.name,
            )
            record_hardware_override(
                summary_meta, existing, hardware, mm, allow_cross_gpu=allow_cross_gpu, context=summary_path.name
            )
        for row in existing.get("rows", []):
            if not (isinstance(row, dict) and "tag" in row):
                continue
            tag = str(row["tag"])
            row_mid = row.get("model_id")
            row_fp = row.get("data_fingerprint")
            row_dg = row.get("data_digest")
            # Resolve legacy rows missing model_id/data_fingerprint from their sibling prediction file
            if not row_mid or not row_fp:
                pred_file = summary_path.parent / f"{tag}.json"
                if pred_file.is_file():
                    try:
                        pred_cfg = json.loads(pred_file.read_text(encoding="utf-8")).get("config", {})
                        row_mid = row_mid or pred_cfg.get("model_id")
                        row_fp = row_fp or pred_cfg.get("fingerprint")
                        row_dg = row_dg or pred_cfg.get("data_digest")
                    except Exception:
                        pass
            if not row_mid or not row_fp:
                raise ValueError(
                    f"Existing summary {summary_path.name} contains row {tag!r} without verifiable "
                    "model_id/data_fingerprint; use a fresh --output-dir to avoid mixing incompatible runs."
                )
            existing_models.add(str(row_mid))
            existing_fps.add(str(row_fp))
            if row_dg:
                existing_digests.add(str(row_dg))
            merged[tag] = {**row, "model_id": str(row_mid), "data_fingerprint": str(row_fp)}
            if row_dg:
                merged[tag]["data_digest"] = str(row_dg)
    revisions = {r.get("model_revision") for r in [*merged.values(), *new_rows]}
    if len(revisions) > 1:
        raise ValueError(f"Incompatible or missing model revision in {summary_path.name}")
    for row in new_rows:
        previous = merged.get(str(row["tag"]))
        if previous and previous.get("config_sha256") != row.get("config_sha256"):
            raise ValueError(f"Conflicting settings for {row['tag']}. Use a fresh --output-dir.")
        mid = row.get("model_id")
        dfp = row.get("data_fingerprint")
        ddg = row.get("data_digest")
        if mid and existing_models and existing_models != {str(mid)}:
            raise ValueError(
                f"Refusing to mix model_id={mid!r} into {summary_path.name} (existing={sorted(existing_models)})."
            )
        if dfp and existing_fps and existing_fps != {str(dfp)}:
            raise ValueError(
                f"Refusing to mix data_fingerprint={dfp!r} into {summary_path.name} (existing={sorted(existing_fps)})."
            )
        if ddg and existing_digests and existing_digests != {str(ddg)}:
            raise ValueError(
                f"Refusing to mix data_digest={ddg!r} into {summary_path.name} (existing={sorted(existing_digests)})."
            )
        merged[str(row["tag"])] = row
    out: dict = {"rows": list(merged.values())}
    if hardware is not None:
        out["hardware"] = hardware
    out.update(summary_meta)
    return out


def _checked_summary(summary_path, config, row, allow_cross_gpu):
    path = summary_path.parent / f"{row['tag']}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8")).get("config")
        if saved != config:
            raise ValueError(f"Conflicting settings in {path.name}. Use a fresh --output-dir.")
    return merge_summary_rows(summary_path, [row], hardware=config["hardware"], allow_cross_gpu=allow_cross_gpu)


def _save_run(summary_path, payload, row, allow_cross_gpu):
    """Recheck under the same lock used for both atomic writes."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = _checked_summary(summary_path, payload["config"], row, allow_cross_gpu)
        if payload["config"].get("cross_gpu_override"):
            summary["cross_gpu_override"] = True
        _write_json(summary_path.parent / f"{row['tag']}.json", payload)
        _write_json(summary_path, summary)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare score mappings and pruning rules on image MLLM benchmarks.")
    ap.add_argument("--backbone", required=True, choices=tuple(DEFAULT_MODELS.keys()))
    ap.add_argument("--model-id", default=None, help="HuggingFace model ID or local checkpoint directory.")
    ap.add_argument("--revision", help="Hub branch, tag or commit to resolve before loading.")
    ap.add_argument("--dataset", required=True, choices=("chartqa", "docvqa", "vqav2_pairs"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", help="Defaults to both rules and mappings, plus full for the standard run.")
    ap.add_argument("--keep-ratios", type=float, nargs="+", default=[0.25, 0.125])
    ap.add_argument("--prune-layer", type=int, help="Defaults to 2, or 0 for HAWK.")
    ap.add_argument("--score-source", choices=("query", "fastv", "hawk"), default="query",
                    help="For Qwen2.5-VL use FastV layer-1 last-token attention or HAWK layer-0 head scores.")
    ap.add_argument("--calibration", default="midrank", help="Use minmax, midrank, rank_power:0.5 or rank_power:2 for custom selectors.")
    ap.add_argument("--mmr-alpha", type=float, default=0.50, help="Diversity weight alpha for mmr_custom.")
    ap.add_argument("--mmr-streaming", action="store_true", help="Use O(N)-memory streaming MMR updates instead of dense Gram.")
    ap.add_argument("--trace-selection", action="store_true",
                    help="Record paired DPP and MMR choices on Qwen2.5-VL at layer 2.")
    ap.add_argument("--save-indices", action="store_true", help="Save the retained visual token indices per input.")
    ap.add_argument("--use-cuda-graph", action="store_true", help="Enable FP32 CUDA Graph caching for Conditional DPP.")
    ap.add_argument("--limit", type=int, default=0, help="Evaluate first N records (0 = full split).")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--allow-cross-gpu",
        action="store_true",
        help="Allow mixing runs across different GPU architectures in the same output directory (logged in metadata).",
    )
    ap.add_argument("--paper-query-span", action="store_true",
                    help="Reproduce the Qwen2.5-VL benchmark suffix removal without extra whitespace trimming.")
    args = ap.parse_args()
    if any(not 0 < r <= 1 for r in args.keep_ratios):
        ap.error("--keep-ratios must be in (0, 1]")
    if args.paper_query_span and args.backbone != "qwen25_vl":
        ap.error("--paper-query-span requires Qwen2.5-VL and the standard question prompt")

    alternative = args.score_source in SOURCE_LAYERS
    if args.prune_layer is None:
        args.prune_layer = SOURCE_LAYERS.get(args.score_source, 2)
    methods = [normalize_method_name(m) for m in (args.methods or (
        SOURCE_METHODS if alternative else ("full", *SOURCE_METHODS)
    ))]
    if alternative:
        if args.backbone != "qwen25_vl" or any(m not in SOURCE_METHODS for m in methods):
            ap.error("FastV and HAWK scores require Qwen2.5-VL and the four standard DPP/MMR methods")
        if args.prune_layer != SOURCE_LAYERS[args.score_source]:
            ap.error(f"{args.score_source} requires --prune-layer {SOURCE_LAYERS[args.score_source]}")
        if args.paper_query_span or args.trace_selection or args.mmr_streaming:
            ap.error("Alternative scores cannot use --paper-query-span, --trace-selection or --mmr-streaming")
    if args.trace_selection and not (
        args.paper_query_span and args.prune_layer == 2 and not args.mmr_streaming
        and "mmr_midrank_a50" in methods and .25 in args.keep_ratios
    ):
        ap.error("--trace-selection requires the Qwen2.5-VL paper span, layer 2 and dense mmr_midrank_a50 at 25%")
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"Unknown method {m!r}; valid choices: {METHODS}")
    if any(m in {"dpp_custom", "mmr_custom"} for m in methods):
        args.calibration = canonical_calibration_name(args.calibration)

    records, data_info, data_fp = load_records(args.data_dir, args.dataset, args.limit)
    data_digest = records_digest(records)
    source_hash = code_sha256(__file__)
    model_id = args.model_id or DEFAULT_MODELS[args.backbone]
    revision, model_revision = resolve_revision(model_id, args.revision)
    model, helper, tokenizer, meta = load_backbone(args.backbone, model_id, device=args.device, revision=revision)
    actual = getattr(model.config, "_commit_hash", None)
    if revision and actual and actual != revision:
        raise ValueError(f"Loaded revision {actual} differs from requested commit {revision}")
    model_dtype = next(model.parameters()).dtype
    attn_impl = resolve_model_attn_impl(model)
    hardware = collect_hardware_provenance(args.device, dtype=model_dtype, attn_impl=attn_impl)
    cross_gpu_overrides = check_directory_hardware_consistency(
        args.output_dir,
        hardware,
        glob_pattern=f"{args.backbone}{_model_suffix(args.backbone, model_id)}_{args.dataset}_*.json",
        allow_cross_gpu=args.allow_cross_gpu,
    )
    pruner = build_pruner(
        args.backbone,
        model,
        tokenizer,
        prune_layer=args.prune_layer,
        use_dpp_graph=args.use_cuda_graph,
    )

    summary_path = args.output_dir / f"summary_{args.backbone}{_model_suffix(args.backbone, model_id)}_{args.dataset}.json"
    for method in methods:
        ratios = [1.0] if method == "full" else args.keep_ratios
        for ratio in ratios:
            pruner.configure(
                method,
                ratio,
                prune_layer=args.prune_layer,
                score_source=args.score_source,
                calibration=args.calibration,
                mmr_alpha=args.mmr_alpha,
                mmr_streaming=args.mmr_streaming,
                use_dpp_graph=args.use_cuda_graph,
            )
            pruner.cfg.paper_query_span = args.paper_query_span
            pruner.cfg.trace_selection = args.trace_selection and method == "mmr_midrank_a50" and ratio == .25
            pruner.save_indices = args.save_indices
            eff_cal = pruner.cfg.effective_calibration()
            eff_alpha = pruner.cfg.effective_mmr_alpha()
            tag = build_eval_output_tag(
                args.backbone,
                args.dataset,
                method,
                ratio,
                pruner.cfg.prune_layer,
                model_id=model_id,
                eff_cal=eff_cal,
                eff_alpha=eff_alpha,
                trace_selection=pruner.cfg.trace_selection,
                score_source=args.score_source,
                use_cuda_graph=args.use_cuda_graph,
                mmr_streaming=args.mmr_streaming,
                limit=args.limit,
                max_new_tokens=args.max_new_tokens,
            )
            if args.paper_query_span:
                tag += "_paper_span"
            if args.save_indices:
                tag += "_indices"
            config = {
                "backbone": args.backbone,
                "model_id": model_id,
                "model_revision": model_revision,
                "dataset": args.dataset,
                "method": method,
                "keep_ratio": ratio,
                "prune_layer": pruner.cfg.prune_layer,
                "score_source": args.score_source,
                "calibration": eff_cal,
                "mmr_alpha": eff_alpha,
                "scope_alpha": 1.0 if method.startswith("scope_") else None,
                "mmr_streaming": args.mmr_streaming,
                "paper_query_span": args.paper_query_span,
                "trace_selection": pruner.cfg.trace_selection,
                "save_indices": args.save_indices,
                "use_cuda_graph": args.use_cuda_graph,
                "limit": args.limit,
                "max_new_tokens": args.max_new_tokens,
                "fingerprint": data_fp,
                "data_digest": data_digest,
                "code_sha256": source_hash,
                "data_info": data_info,
                "hardware": hardware,
                "cross_gpu_override": cross_gpu_overrides or None,
            }
            summary_row = {
                "tag": tag,
                "model_id": model_id,
                "model_revision": model_revision,
                "data_fingerprint": data_fp,
                "data_digest": data_digest,
                "code_sha256": source_hash,
                "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest(),
            }
            _checked_summary(summary_path, config, summary_row, args.allow_cross_gpu)

            preds = []
            for rec in records:
                pred, stats = predict_one(
                    args.backbone,
                    model,
                    helper,
                    tokenizer,
                    meta,
                    pruner,
                    rec,
                    args.dataset,
                    max_new_tokens=args.max_new_tokens,
                )
                row = {
                    "id": rec["id"],
                    "pred": pred,
                    "score": _score_record(args.dataset, pred, rec["answers"]),
                    "n_vis_orig": stats.get("n_vis_orig", 0),
                    "n_vis_kept": stats.get("n_vis_kept", 0),
                    "dpp_fallbacks": stats.get("dpp_fallbacks", 0),
                    "latency_ms": round(stats.get("latency_ms", 0.0), 2),
                    "peak_gb": round(stats.get("peak_gb", 0.0), 3),
                }
                if args.dataset == "vqav2_pairs":
                    row["pair_id"] = rec["pair_id"]
                    row["pair_answer"] = rec["pair_answer"]
                if args.save_indices and method != "full":
                    row["selected"] = retained_indices(stats)
                if "attention" in stats.get("telemetry", {}):
                    row["power_law"] = fit_power_law(stats["telemetry"]["attention"])
                if pruner.cfg.trace_selection:
                    row["trace"] = stats["telemetry"]
                preds.append(row)

            metrics = {
                "n": len(preds),
                "mean_score_pct": round(mean(p["score"] for p in preds) * 100.0, 2) if preds else 0.0,
                "dpp_fallbacks_total": sum(p["dpp_fallbacks"] for p in preds),
                "mean_n_vis_orig": round(mean(p["n_vis_orig"] for p in preds), 1) if preds else 0.0,
                "mean_n_vis_kept": round(mean(p["n_vis_kept"] for p in preds), 1) if preds else 0.0,
                "mean_latency_ms": round(mean(p["latency_ms"] for p in preds), 2) if preds else 0.0,
                "mean_peak_gb": round(mean(p["peak_gb"] for p in preds), 3) if preds else 0.0,
                "max_peak_gb": round(max((p["peak_gb"] for p in preds), default=0.0), 3),
            }
            if args.dataset == "vqav2_pairs":
                metrics["single_image_score_pct"] = metrics.pop("mean_score_pct")
                metrics.update(summarize_vqav2_pairs(preds))

            payload = {"config": config, "metrics": metrics, "predictions": preds}
            _save_run(summary_path, payload, {**summary_row, **metrics}, args.allow_cross_gpu)
            print(f"[DONE] {tag}: {metrics}", flush=True)


if __name__ == "__main__":
    main()
