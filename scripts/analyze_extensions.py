"""Compare score powers, coverage, MMR weights, pruning layers and scorers at 12.5% retention."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_interaction import METHODS, SIZES, MatchedProtocol, paired_units

ALPHAS = (0., .10 / 1.10, .17, .35 / 1.35, .33, .70 / 1.70, .50, .60, .80)
MAPS = ("minmax", "midrank")
ANALYSES = ("powers", "scope", "weights", "layers")
ALL_ANALYSES = (*ANALYSES, "qwen25_layers", "score_sources")
QWEN25_LAYERS = (1, 2, 3, 4)
SOURCE_LAYERS = {"fastv": 2, "hawk": 0}
RHO = .125
DRAWS = 10_000
SEED = 42


def weight_key(mapping, alpha):
    if alpha == 0:
        return "topk"
    if alpha == .5:
        return f"mmr_{mapping}_a50"
    return f"mmr_{mapping}_{alpha:.8f}"


def qwen25_layer_prefix(layer):
    """Layer two reuses the matched query-attention run."""
    return "" if layer == 2 else f"qwen25_layer{layer}_"


def configurations(analyses, score_source="query"):
    """Key runs within a scorer by model, layer, method, mapping and MMR weight."""
    specs = {}
    for method in METHODS:
        mapping = "minmax" if "minmax" in method else "midrank"
        alpha = .5 if method.startswith("mmr") else None
        if score_source != "query":
            if "score_sources" in analyses:
                layer = SOURCE_LAYERS[score_source]
                specs["qwen25_vl", layer, method, mapping, alpha] = f"{score_source}_{method}"
            continue
        if "qwen25_layers" in analyses:
            for layer in QWEN25_LAYERS:
                specs["qwen25_vl", layer, method, mapping, alpha] = qwen25_layer_prefix(layer) + method
        if ("scope" in analyses or ("powers" in analyses and mapping == "midrank")
                or ("weights" in analyses and alpha == .5)):
            specs["qwen25_vl", 2, method, mapping, alpha] = method
        if "layers" in analyses:
            for layer in (2, 3, 4):
                specs["qwen3_vl", layer, method, mapping, alpha] = f"layer{layer}_{method}"
    if score_source != "query":
        return specs
    if "powers" in analyses:
        for power in (.5, 2.):
            for rule in ("dpp", "mmr"):
                specs["qwen25_vl", 2, f"{rule}_custom", f"rank_power:{power}",
                      .5 if rule == "mmr" else None] = f"{rule}_power_{power}"
    if "scope" in analyses:
        for mapping in MAPS:
            specs["qwen25_vl", 2, f"scope_{mapping}", mapping, None] = f"scope_{mapping}"
    if "weights" in analyses:
        specs["qwen25_vl", 2, "topk", None, None] = "topk"
        for mapping in MAPS:
            for alpha in ALPHAS:
                if alpha not in (0., .5):
                    specs["qwen25_vl", 2, "mmr_custom", mapping, alpha] = weight_key(mapping, alpha)
    return specs


def load_scores(matched, extensions, analyses):
    # FastV also prunes at layer 2. Keep its records distinct from the matched run.
    specs = {(source, *spec): key for source in ("query", *SOURCE_LAYERS)
             for spec, key in configurations(analyses, source).items()}
    protocols, runs = {}, {}
    protocol = MatchedProtocol()
    for root in (matched, extensions):
        for path in sorted(root.rglob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or "predictions" not in doc:
                continue
            cfg = doc["config"]
            model, ds = cfg["backbone"], cfg["dataset"]
            if ds not in SIZES or cfg["keep_ratio"] != RHO:
                continue
            source = cfg.get("score_source", "query")
            key = specs.get((source, model, cfg["prune_layer"], cfg["method"],
                             cfg["calibration"], cfg["mmr_alpha"]))
            if key is None:
                continue
            if "qwen25_layers" in analyses and key in METHODS and root != matched:
                raise ValueError(f"Expected matched layer-2 results in {matched}: {path.name}")
            paper_span = model == "qwen25_vl" and source == "query"
            if (cfg.get("cross_gpu_override") or cfg.get("raw_query_span") or cfg.get("mmr_streaming")
                    or cfg.get("trace_selection")
                    or cfg["paper_query_span"] != paper_span
                    or (key.startswith("scope_") and cfg["scope_alpha"] != 1)):
                raise ValueError(f"Unexpected evaluation protocol in {path.name}")
            # Only the query-span policy varies by scorer. Check its expected value
            # above, then compare all remaining runtime fields across the backbone.
            shared = protocol.check(model, ds, dict(cfg, paper_query_span=None), cfg["hardware"])
            name = f"{model}/{ds}" if source == "query" else f"{model}/{ds}/{source}"
            protocols[name] = dict(shared, paper_query_span=paper_span, score_source=source)
            group = runs.setdefault((model, ds), {})
            if key in group:
                raise ValueError(f"Duplicate run for {model}/{ds}/{key}")
            fields = ("id", "n_vis_orig", "n_vis_kept", "score", "pair_id", "pred", "pair_answer")
            group[key] = [{k: r[k] for k in fields if k in r} for r in doc["predictions"]]

    results = {ds: {} for ds in SIZES}
    for model in sorted({spec[1] for spec in specs}):
        keys = [key for spec, key in specs.items() if spec[1] == model]
        for ds in SIZES:
            group = runs.pop((model, ds), {})
            missing = sorted(set(keys) - group.keys())
            if missing:
                raise ValueError(f"Missing {model}/{ds} runs: {missing}")
            values = paired_units(ds, group, RHO, methods=keys)
            results[ds].update(zip(keys, values.T))
    return results, protocols


def contrasts(scores, analyses):
    diffs = {}
    if "powers" in analyses:
        diffs["root"] = scores["dpp_power_0.5"] - scores["mmr_power_0.5"]
        diffs["midrank"] = scores["dpp_midrank"] - scores["mmr_midrank_a50"]
        diffs["square"] = scores["dpp_power_2.0"] - scores["mmr_power_2.0"]
        diffs["square_minus_root"] = diffs["square"] - diffs["root"]
    if "scope" in analyses:
        for rule in ("dpp", "mmr", "scope"):
            suffix = "_a50" if rule == "mmr" else ""
            diffs[rule] = scores[f"{rule}_midrank{suffix}"] - scores[f"{rule}_minmax{suffix}"]
        for rule in ("dpp", "mmr"):
            # SCOPE's lead under Min-Max minus its lead under Midrank.
            diffs[f"lead_reduction_{rule}"] = diffs[rule] - diffs["scope"]
    return diffs


def intervals(data, analyses, draws=DRAWS):
    return paired_intervals([contrasts(data[ds], analyses) for ds in SIZES], draws)


def paired_intervals(benchmark_diffs, draws=DRAWS):
    """Share indices across configurations and weight benchmarks equally."""
    rng = np.random.default_rng(SEED)
    samples = None
    for diffs in benchmark_diffs:
        if not diffs:
            return {}
        n = len(next(iter(diffs.values())))
        if samples is None:
            samples = {k: np.zeros(draws) for k in diffs}
        for start in range(0, draws, 256):
            rows = slice(start, min(start + 256, draws))
            idx = rng.integers(n, size=(rows.stop - start, n))
            for key, diff in diffs.items():
                samples[key][rows] += diff[idx].mean(axis=1) / len(benchmark_diffs)
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in samples.items()}


def summarize(data, analyses, draws=DRAWS):
    means = {ds: {k: float(x.mean()) for k, x in data[ds].items()} for ds in SIZES}
    avg = {k: float(np.mean([m[k] for m in means.values()])) for k in means["chartqa"]}
    means["mean"] = avg
    ci = intervals(data, analyses, draws)
    stats = {k: dict(point=x, ci95=ci[k]) for k, x in contrasts(avg, analyses).items()}
    result = {}
    if "powers" in analyses:
        result["powers"] = {
            "scores": {k: avg[k] for k in ("dpp_power_0.5", "mmr_power_0.5", "dpp_midrank",
                                          "mmr_midrank_a50", "dpp_power_2.0", "mmr_power_2.0")},
            "gaps": {k: stats[k] for k in ("root", "midrank", "square")},
            "square_minus_root": stats["square_minus_root"],
        }
    if "scope" in analyses:
        result["scope"] = {
            "scores": {k: avg[k] for k in (*METHODS, "scope_minmax", "scope_midrank")},
            "changes": {k: stats[k] for k in ("dpp", "mmr", "scope")},
            "lead_reduction": {k: stats[f"lead_reduction_{k}"] for k in ("dpp", "mmr")},
        }
    if "weights" in analyses:
        result["weights"] = {"alphas": list(ALPHAS)}
        for ds, values in means.items():
            result["weights"][ds] = {
                m: [values[weight_key(m, a)] for a in ALPHAS] for m in MAPS
            }

    def comparison(prefix):
        return {m: {ds: v[prefix + m] for ds, v in means.items()} for m in METHODS}

    if "layers" in analyses:
        result["layers"] = {str(layer): comparison(f"layer{layer}_") for layer in (2, 3, 4)}
    if "qwen25_layers" in analyses:
        result["qwen25_layers"] = {
            str(layer): comparison(qwen25_layer_prefix(layer)) for layer in QWEN25_LAYERS
        }
    if "score_sources" in analyses:
        result["score_sources"] = {source: comparison(f"{source}_") for source in SOURCE_LAYERS}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matched", type=Path, required=True)
    ap.add_argument("--extensions", type=Path, required=True)
    ap.add_argument("--analyses", nargs="+", choices=ALL_ANALYSES, default=ANALYSES,
                    help="Select comparisons. Defaults to powers, scope, weights and layers.")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    data, protocols = load_scores(args.matched, args.extensions, args.analyses)
    result = summarize(data, args.analyses)
    result["protocol"] = protocols
    if "powers" in result or "scope" in result:
        result["bootstrap"] = {"seed": SEED, "draws": DRAWS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
