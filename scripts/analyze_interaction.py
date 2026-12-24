"""Paired comparisons for four matched evaluation files per benchmark and budget."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = ("qwen25_vl", "qwen3_vl", "internvl35", "llava_next", "qwen4")
RATIOS = (.25, .125)
SIZES = {"chartqa":2500, "docvqa":5349, "vqav2_pairs":4000}
METHODS = ("dpp_minmax", "mmr_minmax_a50", "dpp_midrank", "mmr_midrank_a50")
NAMES = ("delta_minmax", "delta_midrank", "interaction", "gain_dpp", "gain_mmr")


def paired_units(ds, runs, rho, methods=METHODS):
    """Use the first run's ID order, giving each complementary pair one vote."""
    from scorespacing.metrics import norm_vqa_answer

    first = runs[methods[0]]
    ids = [r["id"] for r in first]
    if len(ids) != len(set(ids)) or len(ids) != SIZES[ds]:
        raise ValueError("Incomplete or duplicate reference records")
    for row in first:
        n = row["n_vis_orig"]
        if n <= 0 or row["n_vis_kept"] != max(1, round(n * rho)):
            raise ValueError(f"Incorrect retention budget at {row['id']} for {rho}")
    columns = []
    for method in methods:
        rows = runs[method]
        index = {r["id"]: r for r in rows}
        if len(rows) != len(ids) or set(index) != set(ids):
            raise ValueError("Mismatched question IDs")
        pairs = defaultdict(list)
        values = []
        for ref in first:
            row = index[ref["id"]]
            if any(row[k] != ref[k] for k in ("n_vis_orig","n_vis_kept")):
                raise ValueError("Token count mismatch")
            if ds == "vqav2_pairs":
                if any(row[k] != ref[k] for k in ("pair_id","pair_answer")):
                    raise ValueError("Pair mismatch")
                pairs[row["pair_id"]].append(norm_vqa_answer(row["pred"]) == row["pair_answer"])
            else:
                values.append(float(row["score"]))
        if ds == "vqav2_pairs":
            if any(len(p) != 2 for p in pairs.values()):
                raise ValueError("Incomplete pair")
            values = [all(p) for p in pairs.values()]
        if not all(0 <= x <= 1 for x in values):
            raise ValueError("Expected fractional scores")
        columns.append(np.array(values, dtype=float)*100)
    return np.column_stack(columns)


def compare_sets(runs, rho, *, hits=None):
    """Align five configurations by question ID. The two halves of a VQA pair have distinct token sets."""
    ids = [row["id"] for row in runs["topk"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate top-k IDs")
    aligned = {m: {r["id"]: r for r in rows} for m, rows in runs.items()}
    for m, rows in runs.items():
        if len(rows) != len(ids) or set(aligned[m]) != set(ids):
            raise ValueError(f"Unmatched question IDs for {m}")
    records = []
    for qid in ids:
        n = aligned["topk"][qid]["n_vis_orig"]
        k = max(1, round(n*rho))
        sets = {}
        for method, index in aligned.items():
            rec = index[qid]
            if (rec["n_vis_orig"], rec["n_vis_kept"]) != (n, k):
                raise ValueError(f"Unmatched budget for {method} at {qid}")
            kept = rec["selected"]
            if len(kept) != k or len(set(kept)) != k or min(kept) < 0 or max(kept) >= n:
                raise ValueError(f"Invalid selection for {method} at {qid}")
            sets[method] = set(kept)
        counts = [len(sets[m] & sets["topk"]) for m in METHODS]
        if hits is not None:
            hits[qid] = counts
        row = {m: count / (2 * k - count) for m, count in zip(METHODS, counts)}
        for rule, left, right in (("dpp", METHODS[0], METHODS[2]), ("mmr", METHODS[1], METHODS[3])):
            row[rule+"_replaced_pct"] = 100 * len(sets[left] - sets[right]) / k
        records.append(row)
    return {key: float(np.mean([v[key] for v in records])) for key in records[0]}


def _power_law(runs):
    """Average full-ranking fits over questions once, independent of pruning budget."""
    output = {}
    for model in MODELS:
        for ds in SIZES:
            rows = runs[model, .125, ds]["topk"]
            if not any("power_law" in r for r in rows):
                continue
            if not all("power_law" in r for r in rows):
                raise ValueError(f"Incomplete power-law fits for {model} on {ds}")
            fits = np.array([[r["n_vis_orig"], r["power_law"]["beta"], r["power_law"]["r2"]] for r in rows])
            if not np.isfinite(fits).all() or np.any((fits[:, 2] < 0) | (fits[:, 2] > 1)):
                raise ValueError(f"Invalid power-law fits for {model} on {ds}")
            output.setdefault(model, {})[ds] = dict(zip(("n_vis_orig", "beta", "r2"), fits.mean(axis=0).tolist()))
    if output and sum(map(len, output.values())) != len(MODELS) * len(SIZES):
        raise ValueError("Power-law fits are missing for some model or benchmark")
    return output


def _contrasts(scores):
    a, b, c, d = scores.T
    return a - b, c - d, (c - d) - (a - b), c - a, d - b


def _estimates(means, points, draws, *, overall):
    """The ten mean interactions and thirty benchmark interactions are separate families."""
    out = {"means": dict(zip(METHODS, means.tolist()))}
    bounds = np.percentile(draws, [2.5, 97.5, .25, 99.75], axis=0)
    for i, name in enumerate(NAMES):
        out[name] = {"point": float(points[i]), "ci95": bounds[:2, i].tolist()}
        if overall:
            out[name]["ci995"] = bounds[2:, i].tolist()
    interaction = out["interaction"]
    values = draws[:, 2]
    tails = int(min(np.count_nonzero(values <= 0), np.count_nonzero(values >= 0)))
    interaction["p"] = min(1., 2 * (1 + tails) / (len(values) + 1))
    if overall:
        lo, hi = interaction["ci995"]
        significant = lo > 0 or hi < 0
    else:
        significant = interaction["p"] < .05 / (len(MODELS) * len(RATIOS) * len(SIZES))
    a, b = out["delta_minmax"], out["delta_midrank"]
    reversal = a["point"] * b["point"] < 0
    opposite = a["ci95"][1] < 0 < b["ci95"][0] or b["ci95"][1] < 0 < a["ci95"][0]
    out["observed"] = reversal
    out["significant"] = significant
    out["supported"] = reversal and significant and opposite
    return out


def bootstrap(inputs, draws=10000, *, shared_draws=None, clusters=None):
    """Use the same sampled indices for every method, model and budget after ID alignment."""
    rng = np.random.default_rng(42)
    replicates = np.zeros((draws, len(NAMES)))
    benchmarks = {}
    for ds in SIZES:
        scores = inputs[ds]
        if scores.ndim != 2 or scores.shape[1] != len(METHODS) or not len(scores):
            raise ValueError(f"Invalid score matrix for {ds}")
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite scores for {ds}")
        diff = _contrasts(scores)
        if clusters is not None:
            # Draw whole image components, retaining the original weight of each
            # question or pair even when component sizes differ.
            labels = np.asarray(clusters[ds])
            if labels.shape != (len(scores),) or labels.dtype.kind not in "iu":
                raise ValueError(f"Invalid image clusters for {ds}")
            _, group, sizes = np.unique(labels, return_inverse=True, return_counts=True)
            diff = [np.bincount(group.ravel(), weights=col) for col in diff]
        n = len(diff[0])
        sample = np.empty_like(replicates)
        for start in range(0, draws, 256):
            sl = slice(start, min(start + 256, draws))
            idx = rng.integers(n, size=(sl.stop - start, n))
            if clusters is not None:
                denominator = sizes[idx].sum(axis=1)
            for j, col in enumerate(diff):
                if clusters is None:
                    sample[sl, j] = col[idx].mean(axis=1)
                else:
                    sample[sl, j] = col[idx].sum(axis=1) / denominator
        means = scores.mean(axis=0)
        benchmarks[ds] = _estimates(means, _contrasts(means), sample, overall=False)
        replicates += sample
    replicates /= len(SIZES)
    means = np.mean([inputs[ds].mean(axis=0) for ds in SIZES], axis=0)
    out = _estimates(means, _contrasts(means), replicates, overall=True)
    out["benchmarks"] = benchmarks
    if shared_draws is not None:
        shared_draws.append(replicates)
    return out


def reversal_summary(cells):
    def count(rows):
        return {key: sum(row[key] for row in rows) for key in ("observed", "significant", "supported")}

    by_ds = {ds: count([c["benchmarks"][ds] for c in cells.values()]) for ds in SIZES}
    same = [sum(row["observed"] and row["delta_minmax"]["point"] * c["delta_minmax"]["point"] > 0
                for row in c["benchmarks"].values()) for c in cells.values() if c["observed"]]
    return dict(overall=count(cells.values()), benchmarks=by_ds, total=count(by_ds.values()),
                same_direction_on_at_least_two=sum(n >= 2 for n in same),
                same_direction_on_all=same.count(len(SIZES)))


def mean_absolute_changes(cells, rho, shared_draws=None):
    """Compare absolute contrasts after averaging scores, holding the five models fixed."""
    rows = [row for key, row in cells.items() if key.endswith(f"__r{rho}")]

    def switches(group):
        def average(keys):
            return float(np.mean([abs(r[k]["point"]) for r in group for k in keys]))
        return {"mapping": average(("gain_dpp", "gain_mmr")),
                "rule": average(("delta_minmax", "delta_midrank"))}

    out = switches(rows)
    out["benchmarks"] = {ds: switches([row["benchmarks"][ds] for row in rows]) for ds in SIZES}
    out["point"] = out["mapping"] - out["rule"]
    out["difference_from_table"] = round(round(out["mapping"], 2) - round(out["rule"], 2), 2)
    if shared_draws is not None:
        values = np.abs(np.stack(shared_draws))  # model x draw x contrast
        mapping = values[:, :, 3:5].mean(axis=(0, 2))
        rule = values[:, :, :2].mean(axis=(0, 2))
        out["ci95"] = np.percentile(mapping - rule, [2.5, 97.5]).tolist()
    return out


def _unit_ids(ds, rows):
    if ds != "vqav2_pairs":
        return [row["id"] for row in rows]
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append((row["id"], row["pair_answer"]))
    return [tuple(sorted(pair)) for pair in pairs.values()]


def _aligned_scores(ds, group, rho, reference):
    scores = paired_units(ds, group, rho)
    ids = _unit_ids(ds, group[METHODS[0]])
    order = reference.setdefault(ds, ids)
    if ids != order:
        index = {qid: i for i, qid in enumerate(ids)}
        if set(index) != set(order):
            raise ValueError(f"Unmatched questions or pairs across models and budgets for {ds}")
        scores = scores[[index[qid] for qid in order]]
    return scores


def fallback_sensitivity(groups, inputs, reference):
    """Exclude affected questions or entire complementary pairs from all four runs."""
    steps, removed, effects = {}, {}, []
    identical = True
    for ds, group in groups.items():
        affected = set()
        for method in ("dpp_minmax", "dpp_midrank"):
            rows = group[method]
            total = sum(r["dpp_fallbacks"] for r in rows)
            if total:
                steps.setdefault(ds, {})[method] = total
                affected.update(r["id"] for r in rows if r["dpp_fallbacks"])
        scores = inputs[ds]
        if affected:
            keys = reference[ds]
            if ds == "vqav2_pairs":
                mask = [any(qid in affected for qid, _ in pair) for pair in keys]
            else:
                mask = [qid in affected for qid in keys]
            removed[ds] = sorted(affected)
            identical &= bool(np.all(np.ptp(scores[mask], axis=1) == 0))
            scores = scores[~np.array(mask)]
        if len(scores):
            effects.append(_contrasts(scores.mean(axis=0))[2])
    result = {"steps": steps, "questions": removed}
    if removed:
        result["identical_scores_on_removed_units"] = identical
        result["interaction_without_fallback"] = float(np.mean(effects)) if len(effects) == len(SIZES) else None
    return result


def _selection(groups, rho, common):
    benchmarks = {}
    losses = []
    for ds, group in groups.items():
        hits = {}
        benchmarks[ds] = compare_sets(group, rho, hits=hits)
        # For fixed k, Jaccard overlap increases strictly with the number of hits.
        for qid, (a, b, c, d) in hits.items():
            losses.append(a - c)
            flags = common.setdefault((ds, qid), [True, True])
            flags[0] &= a > c and b < d
            flags[1] &= a > b and c < d
    mean = {key: float(np.mean([r[key] for r in benchmarks.values()])) for key in benchmarks["chartqa"]}
    return dict(benchmarks=benchmarks, mean=mean,
                dpp_topk_loss=dict(minimum=min(losses), median=float(np.median(losses))))


def analyze(runs, with_sets=False, draws=10000):
    required = METHODS + ("topk",) if with_sets else METHODS
    cells, common, reference, changes = {}, {}, {}, {}
    for rho in RATIOS:
        shared = []
        for model in MODELS:
            groups = {ds: runs.get((model, rho, ds), {}) for ds in SIZES}
            for ds, group in groups.items():
                if set(group) != set(required):
                    raise ValueError(f"Incomplete set of runs for {model}, {rho}, {ds}")
            inputs = {ds: _aligned_scores(ds, group, rho, reference) for ds, group in groups.items()}
            cell = bootstrap(inputs, draws, shared_draws=shared)
            cell["fallback"] = fallback_sensitivity(groups, inputs, reference)
            if with_sets:
                cell["selection"] = _selection(groups, rho, common)
            cells[f"{model}__r{rho}"] = cell
        changes[str(rho)] = mean_absolute_changes(cells, rho, shared)
    output = {"cells": cells, "mean_absolute_changes": changes, "reversals": reversal_summary(cells)}
    trace_rows = [r for ds in SIZES for r in runs["qwen25_vl", .25, ds]["mmr_midrank_a50"]]
    if any("trace" in r for r in trace_rows):
        if not all("trace" in r and r["trace"]["mmr"]["n"] == r["n_vis_orig"] for r in trace_rows):
            raise ValueError("Missing or misaligned Qwen2.5-VL selection traces")
        from scorespacing.spacing import summarize_traces
        output["traces"] = summarize_traces([dict(r["trace"], id=r["id"]) for r in trace_rows])
    if with_sets:
        fits = _power_law(runs)
        if fits:
            output["power_law"] = fits
        if len(common) != sum(SIZES.values()):
            raise ValueError("Unmatched question IDs in cross-model selection comparison")
        mean = {}
        for rho in RATIOS:
            rows = [cells[f"{m}__r{rho}"]["selection"]["mean"] for m in MODELS]
            mean[str(rho)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        output["selection_summary"] = dict(n=len(common), mean=mean,
                                           opposing_shifts=sum(v[0] for v in common.values()),
                                           reversed_leaders=sum(v[1] for v in common.values()))
    return output


class MatchedProtocol:
    """Compare data across backbones and keep each backbone's runtime fixed."""

    def __init__(self):
        self.models = {}
        self.datasets = {}

    def check(self, model, ds, cfg, hardware):
        protocol = {key: cfg.get(key) for key in ("model_id", "code_sha256", "max_new_tokens")}
        protocol["hardware"] = hardware
        if not all(protocol.values()) or not cfg.get("data_digest"):
            raise ValueError(f"Incomplete evaluation metadata for {model}/{ds}")
        if cfg.get("cross_gpu_override") or cfg.get("enable_thinking") or cfg.get("raw_query_span"):
            raise ValueError(f"Unexpected evaluation protocol for {model}/{ds}")
        for key in ("model_revision", "min_pixels", "max_pixels", "paper_query_span", "mmr_streaming"):
            protocol[key] = cfg.get(key)
        ref = self.models.setdefault(model, protocol)
        for key, value in protocol.items():
            if ref[key] != value:
                raise ValueError(f"Mismatched evaluation for {model}/{ds}: {key}")
        if self.datasets.setdefault(ds, cfg["data_digest"]) != cfg["data_digest"]:
            raise ValueError(f"Mismatched evaluation for {model}/{ds}: data_digest")
        return dict(protocol, data_digest=cfg["data_digest"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--with-sets", action="store_true",
                    help="Also compare saved top-k, DPP and MMR visual indices by question.")
    args = ap.parse_args()
    required = METHODS + ("topk",) if args.with_sets else METHODS
    runs = defaultdict(dict)
    signatures = {}
    protocol = MatchedProtocol()
    for path in sorted(args.inputs.rglob("*")):
        if path.suffix == ".json":
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or "predictions" not in doc:
                continue
            cfg,rows = doc["config"],doc["predictions"]
            hw = cfg["hardware"]
        elif path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as f:
                header = json.loads(next(f))
                if header.get("cross_gpu_override"):
                    raise ValueError(f"Mixed hardware in {path.name}")
                cfg,hw = header["config"],header["hardware"]
                rows = list(map(json.loads,f))
        else:
            continue
        ds,m,rho = cfg["dataset"],cfg["method"],cfg["keep_ratio"]
        if cfg.get("score_source", "query") != "query":
            continue
        if ds not in SIZES or m not in required or rho not in RATIOS:
            continue
        model = cfg.get("backbone","qwen4")
        if bool(cfg.get("paper_query_span")) != (model == "qwen25_vl"):
            raise ValueError(f"Unexpected query span for {model}")
        key = (model,rho,ds)
        if model not in MODELS or m in runs[key] or cfg["prune_layer"] != (3 if model=="qwen4" else 2):
            raise ValueError(f"Duplicate run or incorrect pruning layer for {key}")
        signatures[key] = protocol.check(model, ds, cfg, hw)
        for row in rows:
            if "selected" in row:
                if args.with_sets:
                    row["selected"] = np.asarray(row["selected"], dtype=np.int32)
                else:
                    del row["selected"]
        runs[key][m] = rows
    output = analyze(runs, with_sets=args.with_sets)
    output["protocol"] = {str(k): v for k, v in signatures.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
