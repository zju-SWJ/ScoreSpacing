"""Recompute paper results from the bundled numerical records using NumPy alone."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_extensions as ext
from scripts import analyze_interaction as ai


def load_evidence(root):
    sums = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    data = {}
    supplements = {}
    for ds in (*ai.SIZES, "additional_benchmarks", "ablations", "image_clusters"):
        path = root / f"{ds}.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sums[path.name]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        doc = json.loads(raw)
        if ds not in ai.SIZES:
            supplements[ds] = doc
            continue
        n = ai.SIZES[ds]
        data[ds] = doc
        units = n // 2 if ds == "vqav2_pairs" else n
        for model in ai.MODELS:
            for rho in ai.RATIOS:
                key = f"{model}__r{rho}"
                scores = np.column_stack([doc["scores"][key][m] for m in ai.METHODS])
                if scores.shape != (units, 4) or not np.all((scores >= 0) & (scores <= 1)):
                    raise ValueError(f"Invalid score matrix: {ds}/{key}")
                doc["scores"][key] = scores * 100.
            doc["selection"][model] = columns(doc["selection"][model], n)
        doc["first"] = columns(doc["first"], n)
    return data, supplements


def additional_benchmarks(doc, draws=ext.DRAWS):
    """Table 6 uses displayed scores for gaps and paired question scores for CIs."""
    result = {}
    for ds, size in (("textvqa", 5000), ("ai2d", 3088), ("pope", 9000)):
        scores = columns(doc[ds], size)
        result[ds] = {}
        diffs = {}
        for mapping in ext.MAPS:
            pair = [scores[f"dpp_{mapping}"], scores[f"mmr_{mapping}_a50"]]
            if np.min(pair) < 0 or np.max(pair) > 1:
                raise ValueError(f"Invalid score for {ds}")
            dpp, mmr = [round(float(np.mean(x))*100, 2) for x in pair]
            result[ds][mapping] = dict(dpp=dpp, mmr=mmr, gap=round(dpp-mmr, 2))
            diffs[mapping] = 100.0 * (pair[0] - pair[1])
        # Each benchmark has its own interval. Both mappings share the same draws.
        for mapping, bounds in ext.paired_intervals([diffs], draws).items():
            result[ds][mapping]["ci95"] = bounds
    return result


def columns(values, size):
    result = {}
    for key, values_ in values.items():
        x = np.asarray(values_)
        if x.shape != (size,) or not np.all(np.isfinite(x)):
            raise ValueError(f"Invalid column: {key}")
        result[key] = x
    return result


def first_disagreement(data):
    f = {name: np.concatenate([d["first"][name] for d in data.values()])
         for name in data["chartqa"]["first"]}
    before = f["before"].astype(bool)
    lower = f["midrank_rank"] > f["mm_rank"]
    higher = f["midrank_rank"] < f["mm_rank"]
    n = np.concatenate([d["selection"]["qwen25_vl"]["tokens"] for d in data.values()])
    correct = (before & lower) | (~before & higher)
    out = {
        "n": len(n),
        "dpp_step2_pct": 100 * float(np.mean(f["dpp_step"] == 2)),
        "dpp_both_top5_pct": 100 * float(np.mean(np.minimum(f["dpp_rank_score_mm"],
                                                             f["dpp_rank_score_midrank"]) >= .95)),
        "dpp_smaller_ratio": int(sum(f["dpp_ratio_sq_midrank"] < f["dpp_ratio_sq_mm"])),
        "dpp_lower_rank_larger_residual": int(sum((f["dpp_rank_score_midrank"] < f["dpp_rank_score_mm"]) &
                                                 (f["dpp_residual_sq_midrank"] > f["dpp_residual_sq_mm"]))),
        "mmr_lower_pct": 100 * float(lower.mean()),
        "mmr_exceptions": [{name: f[name][i].item() for name in
                            ("mm_rank", "midrank_rank", "pivot", "gap_mm", "gap_midrank")}
                           for i in np.flatnonzero(~correct)],
    }
    for label, mask in (("before", before), ("after", ~before)):
        out[label] = dict(correct=int(sum(mask & correct)), incorrect=int(sum(mask & ~correct)))
    for rho in ai.RATIOS:
        k = np.rint(n * rho).astype(int)
        steps, counts = f[f"{rho}/later_steps"], f[f"{rho}/later_higher"]
        if (np.any(steps != k - f["mmr_step"]) or np.any(steps <= 0)
                or np.any(counts < 0) or np.any(counts > steps) or np.any(f["dpp_step"] > k)):
            raise ValueError("Invalid post-disagreement counts")
        out[str(rho)] = dict(
            both_topk=int(sum(lower & (np.maximum(f["mm_rank"], f["midrank_rank"]) <= k))),
            later_higher_median_pct=100 * float(np.median(counts[lower] / steps[lower])),
            final_overlap_higher_pct=100 * float(f[f"{rho}/overlap_up"][lower].mean()))
    return out


def selection(data):
    fits, cells = {}, {}
    flags = {ds: np.ones((2, size), dtype=bool) for ds, size in ai.SIZES.items()}
    for model in ai.MODELS:
        fits[model] = {}
        for rho in ai.RATIOS:
            benchmarks, losses = {}, []
            for ds, doc in data.items():
                x = doc["selection"][model]
                fits[model][ds] = {v: float(x[v].mean()) for v in ("tokens","beta_all","r2_all")}
                k = np.maximum(1, np.rint(x["tokens"] * rho))
                hit = [x[f"{rho}/{m}"] for m in ai.METHODS]
                shared = [x[f"{rho}/{r}_shared"] for r in ("dpp","mmr")]
                if any(np.any((v < 0) | (v > k) | (v != np.rint(v))) for v in hit + shared):
                    raise ValueError(f"Invalid intersection size: {model}/{ds}/{rho}")
                a,b,c,d = hit
                flags[ds][0] &= (a > c) & (b < d)
                flags[ds][1] &= (a > b) & (c < d)
                losses.extend(a - c)
                values = {m: float(np.mean(v / (2*k-v))) for m,v in zip(ai.METHODS,hit)}
                for rule, v in zip(("dpp","mmr"),shared):
                    values[rule+"_replaced_pct"] = 100 * float(np.mean((k-v)/k))
                benchmarks[ds] = values
            mean = {m: float(np.mean([v[m] for v in benchmarks.values()])) for m in benchmarks["chartqa"]}
            cells[f"{model}__r{rho}"] = dict(benchmarks=benchmarks, mean=mean,
                dpp_topk_loss=dict(minimum=int(min(losses)),median=float(np.median(losses))))
    joint = np.concatenate(list(flags.values()), axis=1)
    means = {str(rho): {rule: float(np.mean([cells[f"{m}__r{rho}"]["mean"][rule+"_replaced_pct"]
                                              for m in ai.MODELS])) for rule in ("dpp","mmr")} for rho in ai.RATIOS}
    return dict(power_law=fits, cells=cells, replacement_pct=means,
                opposing_pct=100*float(joint[0].mean()), reversed_pct=100*float(joint[1].mean()))


def performance(data):
    cells, changes = {}, {}
    for rho in ai.RATIOS:
        shared = []
        for model in ai.MODELS:
            key = f"{model}__r{rho}"
            inputs = {ds: doc["scores"][key] for ds, doc in data.items()}
            cells[key] = ai.bootstrap(inputs, shared_draws=shared)
        changes[str(rho)] = ai.mean_absolute_changes(cells, rho, shared)
    key = "llava_next__r0.25"
    dropped = data["docvqa"]["fallback"]
    effects = []
    for ds, doc in data.items():
        x = doc["scores"][key]
        if ds == "docvqa":
            x = np.delete(x, list(map(int, dropped)), axis=0)
        effects.append(ai._contrasts(x.mean(axis=0))[2])
    fallback = dict(steps=sum(dropped.values()), questions=len(dropped), interaction=float(np.mean(effects)))
    return dict(cells=cells, reversals=ai.reversal_summary(cells),
                mean_absolute_changes=changes, fallback=fallback)


def image_sensitivity(data, clusters, draws=ext.DRAWS):
    """Repeat the paired comparison with shared-image clusters (Appendix C.3)."""
    if set(clusters) != set(ai.SIZES):
        raise ValueError("Missing or unexpected cluster sets")
    cells = {}
    for key in data["chartqa"]["scores"]:
        inputs = {ds: doc["scores"][key] for ds, doc in data.items()}
        cells[key] = ai.bootstrap(inputs, draws=draws, clusters=clusters)
    return dict(cluster_counts={ds: len(set(ids)) for ds, ids in clusters.items()},
                reversals=ai.reversal_summary(cells)["overall"],
                interaction_ci995={key: c["interaction"]["ci995"] for key, c in cells.items()})


def extensions(data, ablations):
    inputs = {}
    for ds, doc in data.items():
        values = {k: np.array(v) for k,v in doc["extensions"].items()}
        for i, method in enumerate(ai.METHODS):
            values[method] = doc["scores"]["qwen25_vl__r0.125"][:,i]
            values["layer2_"+method] = doc["scores"]["qwen3_vl__r0.125"][:,i]
            for layer in ext.QWEN25_LAYERS:
                if layer != 2:
                    row = ablations["qwen25_layers"][str(layer)][method]
                    values[ext.qwen25_layer_prefix(layer) + method] = np.array([row[ds]])
            for source in ext.SOURCE_LAYERS:
                row = ablations["score_sources"][source][method]
                values[f"{source}_{method}"] = np.array([row[ds]])
        inputs[ds] = values
    return ext.summarize(inputs, ext.ALL_ANALYSES)


def example(row):
    token = row["token"]
    scores = np.array(row["scores"])
    return dict(rank=1+int(sum(scores > scores[token])),
                retained={name: token in ids for name,ids in row["selected"].items()},
                answers=row["answers"])


def verify(result):
    """Compare recomputed values with published checkpoints at display precision."""
    first = result["first_disagreement"]
    sel = result["selection"]
    perf = result["performance"]
    other = result["extensions"]
    qwen = perf["cells"]["qwen3_vl__r0.25"]
    clustered = result["image_sensitivity"]
    changed = [key for key, (lo, hi) in clustered["interaction_ci995"].items()
               if (lo > 0 or hi < 0) != perf["cells"][key]["significant"]]
    if changed != ["llava_next__r0.125"]:
        raise ValueError(f"Unexpected change under image clustering: {changed}")

    def block(rows):
        # Each row follows the printed benchmark order, then the equal-weight mean.
        order = ("dpp_minmax", "dpp_midrank", "mmr_minmax_a50", "mmr_midrank_a50")
        return [[scores[m][ds] for ds in (*ai.SIZES, "mean")] for scores in rows for m in order]

    checks = {
        "Figure 1 (rank, retained patch, recorded answers)": (
            [result["example"]["rank"], *result["example"]["retained"].values(),
             *result["example"]["answers"].values()], [60,1,0,0,1,120,138,138,120]),
        "Table 1 (Qwen2.5-VL fit on ChartQA)": (
            list(sel["power_law"]["qwen25_vl"]["chartqa"].values())[1:], [1.01, .903]),
        "Section 4.2 (first MMR disagreement)": ([first[k][m] for k in ("before","after") for m in ("correct","incorrect")],
                    [9455,1,2393,0]),
        "Section 4.2 (joint overlap)": ([sel["opposing_pct"],sel["reversed_pct"]], [95.92,58.15]),
        "Table 2": ([sel["replacement_pct"][str(r)][rule] for rule in ("dpp","mmr") for r in ai.RATIOS],
                    [15.05,28.84,50.22,53.93]),
        "Table 3 (Qwen3-VL at 25%)": (list(qwen["means"].values()), [59.37,64.32,62.07,60.64]),
        "Figure 3": ([perf["reversals"]["overall"][k] for k in ("observed","significant")], [8,7]),
        "Table 4": ([other["powers"]["gaps"][k]["point"] for k in ("root","midrank","square")],
                    [-1.59,.36,.98]),
        "Table 5": ([other["scope"]["changes"][k]["point"] for k in ("dpp","mmr","scope")],
                    [5.76,4.62,-1.54]),
        "Table 6": ([row[k] for ds in result["additional_benchmarks"].values()
                     for row in ds.values() for k in ("dpp","mmr","gap")],
                    [80.10,75.90,4.20,79.45,80.20,-.75,75.36,76.55,-1.19,
                     76.59,76.65,-.06,83.09,83.88,-.79,84.31,83.81,.50]),
        "Table 6 (paired 95% CIs)": (
            [result["additional_benchmarks"][ds][mapping]["ci95"]
             for ds in ("textvqa", "ai2d", "pope") for mapping in ext.MAPS],
            [[3.38, 5.00], [-1.38, -.12], [-2.40, 0.00], [-1.04, .91], [-1.28, -.30], [.19, .81]]),
        "Table 7": ([perf["mean_absolute_changes"][str(r)][k] for r in ai.RATIOS for k in ("mapping","rule")],
                    [2.41,1.55,3.23,1.43]),
        "Table 8 (Qwen2.5-VL on ChartQA at 25%, matched rows)": (
            list(perf["cells"]["qwen25_vl__r0.25"]["benchmarks"]["chartqa"]["means"].values()),
            [64.36,64.56,65.72,66.56]),
        "Table 9 (Qwen2.5-VL mean changes at 25%)": (
            [perf["cells"]["qwen25_vl__r0.25"][name]["point"] for name in ("gain_dpp", "gain_mmr")],
            [2.59,2.07]),
        "Table 10 (paired shifts)": ([cell["interaction"]["point"] for cell in perf["cells"].values()],
                                      [.52,6.38,-4.11,-2.87,-1.32,1.14,6.11,-2.20,1.72,-2.27]),
        "Table 11": ([perf["reversals"]["total"][k] for k in ("observed","significant","supported")],
                     [19,16,6]),
        "Figure 4 (peak means)": ([max(other["weights"]["mean"][key]) for key in ext.MAPS],
                                   [57.41,61.42]),
        "Appendix C.3 (shared images)": (
            [clustered["reversals"][k] for k in ("observed", "significant", "supported")], [8,6,3]),
        "Table 12 (Qwen2.5-VL layers)": (
            block(other["qwen25_layers"][k] for k in ('1', '2', '3', '4')),
            [
                [54.80, 55.80, 54.80, 55.13],
                [56.48, 61.20, 61.40, 59.69],
                [52.76, 56.40, 60.60, 56.59],
                [56.52, 62.31, 60.65, 59.83],
                [51.04, 54.44, 59.05, 54.84],
                [54.88, 61.68, 65.25, 60.60],
                [52.00, 52.96, 61.90, 55.62],
                [55.96, 61.56, 63.20, 60.24],
                [44.36, 54.79, 61.15, 53.43],
                [52.08, 61.64, 66.40, 60.04],
                [50.60, 52.94, 62.05, 55.20],
                [50.36, 60.50, 64.60, 58.49],
                [43.32, 61.30, 61.30, 55.31],
                [52.80, 65.59, 67.05, 61.81],
                [51.56, 55.23, 61.90, 56.23],
                [51.00, 65.26, 64.95, 60.40],
            ]),
        "Table 13 (Qwen3-VL layers)": (
            block(other["layers"][k] for k in ('2', '3', '4')),
            [
                [30.76, 42.26, 54.25, 42.42],
                [37.72, 47.74, 59.70, 48.39],
                [41.60, 43.73, 56.15, 47.16],
                [37.44, 47.25, 56.35, 47.01],
                [42.20, 48.76, 60.60, 50.52],
                [49.64, 55.01, 62.60, 55.75],
                [44.72, 47.71, 56.20, 49.54],
                [49.28, 54.37, 61.15, 54.93],
                [31.96, 47.55, 53.15, 44.22],
                [42.20, 52.89, 58.30, 51.13],
                [43.96, 45.73, 55.95, 48.55],
                [41.04, 51.89, 56.45, 49.79],
            ]),
        "Table 14 (FastV and HAWK scores)": (
            block(other["score_sources"][k] for k in ('fastv', 'hawk')),
            [
                [52.84, 50.06, 54.80, 52.57],
                [56.00, 62.09, 61.90, 60.00],
                [49.80, 52.03, 58.50, 53.44],
                [56.48, 61.41, 60.90, 59.60],
                [54.92, 62.08, 62.70, 59.90],
                [54.44, 62.34, 62.15, 59.64],
                [55.84, 64.09, 63.15, 61.03],
                [56.84, 66.47, 62.15, 61.82],
            ]),
    }
    for label,(actual,expected) in checks.items():
        np.testing.assert_allclose(actual, expected, atol=.005, rtol=0, err_msg=label)
        print(f"PASS  {label}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/verified.json"))
    args = ap.parse_args()
    data, supplements = load_evidence(ROOT/"evidence")
    print("Evidence checksums verified. Running 10,000 paired resamples with seed 42.", flush=True)
    result = dict(example=example(data["chartqa"]["example"]), first_disagreement=first_disagreement(data),
                  selection=selection(data), performance=performance(data), extensions=extensions(data, supplements["ablations"]),
                  image_sensitivity=image_sensitivity(data, supplements["image_clusters"]),
                  additional_benchmarks=additional_benchmarks(supplements["additional_benchmarks"]))
    verify(result)
    counts = result["performance"]["reversals"]["overall"]
    print(f"Observed reversals: {counts['observed']}/10. Significant gap shifts: {counts['significant']}/10.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix+".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print(f"All checkpoints passed. Full results: {args.output}")


if __name__ == "__main__":
    main()
