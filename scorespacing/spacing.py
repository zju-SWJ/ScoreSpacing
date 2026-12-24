"""Paired selection diagnostics on a single fixed score and feature tensor."""

from statistics import median

import torch
from .calibrate import calibrate_scores
from .selectors import _dpp_quality, select_dpp, select_mmr


def retained_indices(stats: dict) -> list[int]:
    """Materialize the local visual indices after decoding, outside the selection timer."""
    n, k = stats["n_vis_orig"], stats["n_vis_kept"]
    if not 0 < k <= n:
        raise ValueError("Missing or inconsistent visual token budget.")
    if k == n:
        return list(range(n))
    indices = stats["selected"].tolist()
    if len(indices) != k or len(set(indices)) != k or min(indices) < 0 or max(indices) >= n:
        raise ValueError("Invalid retained indices.")
    return indices


def replacement_rate(first: torch.Tensor, second: torch.Tensor) -> float:
    """Fraction of a fixed-size token set replaced under a change of score map."""
    k = first.numel()
    if first.ndim != 1 or second.shape != first.shape or not k:
        raise ValueError("Expected nonempty index vectors of the same length.")
    if first.unique().numel() != k or second.unique().numel() != k:
        raise ValueError("Each retained token must occur exactly once.")
    return int((~torch.isin(first, second)).sum()) / k


def _validate(features, scores, k):
    n = scores.numel()
    if scores.ndim != 1 or features.ndim != 2 or features.shape[0] != n:
        raise ValueError("Expected one score per feature vector")
    if not max(1, round(n * .25)) <= k < n:
        raise ValueError("A trace must cover both pruning budgets")
    if not torch.isfinite(features).all():
        raise ValueError("Features must be finite")


def _compare_paths(scores, a, b):
    """The two budgets are nested prefixes. Count the first disagreement only once."""
    n = scores.numel()
    order = scores.argsort(descending=True, stable=True)
    ranks = order.argsort() + 1
    diff = torch.where(a != b)[0]
    out = {"n": n, "step": None}
    if diff.numel():
        j = int(diff[0])
        # Last ranks in tie groups locate candidates relative to m* (Appendix B).
        # Stable positions determine membership in the fixed-size top-k set.
        out.update(step=j+1, m_mm=int(ranks[a[j]]), m_rc=int(ranks[b[j]]),
                   last_mm=int((scores >= scores[a[j]]).sum()),
                   last_rc=int((scores >= scores[b[j]]).sum()))
    for rho in (.125, .25):
        k = max(1, round(n * rho))
        x, y = (int((ranks[path[:k]] <= k).sum()) for path in (a, b))
        out[str(rho)] = dict(k=k, j_mm=x/(2*k-x), j_rc=y/(2*k-y), topk_loss=x-y)
    return out, order


def trace_mmr(features, scores, k):
    """Replay MMR with the paper's fixed diversity weight of 0.5."""
    _validate(features, scores, k)
    scores = scores.float()
    maps = ("minmax", "midrank")
    a, b = (select_mmr(features, scores, k, calibration=c, selection_order=True) for c in maps)
    out, order = _compare_paths(scores, a, b)
    r, u = (calibrate_scores(scores, mode=c).double() for c in maps)
    gap = (r - u)[order]
    out["m_star_emp"] = int(torch.where(gap == gap.min())[0][-1]) + 1
    if out["step"] is not None:
        step = out["step"]  # one-based, so [step:] excludes the first disagreement
        i, j = a[step-1], b[step-1]
        out.update(gap_mm=float(abs(r[i] - r[j])), gap_rc=float(abs(u[i] - u[j])))
        for rho in ("0.125", "0.25"):
            end = out[rho]["k"]
            higher = scores[b[step:end]] > scores[a[step:end]]
            out[rho].update(later_steps=higher.numel(), later_higher=int(higher.sum()))
    return out


def _residuals(features, prefix, candidates):
    """Squared distances to the common span, independent of weighted DPP fallbacks."""
    unit = torch.nn.functional.normalize(features.float(), dim=-1)
    basis = []
    for v in unit[prefix]:
        if basis:
            q = torch.stack(basis, dim=1)
            v = v - q @ (q.T @ v)
        norm = v.norm()
        if norm > 1e-7:
            basis.append(v / norm)
    x = unit[candidates]
    if basis:
        q = torch.stack(basis, dim=1)
        x = x - (x @ q) @ q.T
    return x.square().sum(dim=1).clamp(0, 1).tolist()


def trace_dpp(features, scores, k):
    """Compare the same two candidates at the first disagreement under both maps."""
    _validate(features, scores, k)
    scores = scores.float()
    maps = ("minmax", "midrank")
    (a, fa), (b, fb) = (select_dpp(features, scores, k, calibration=c, selection_order=True)
                        for c in maps)
    out, order = _compare_paths(scores, a, b)
    gaps = -scores[order].double().diff()
    out.update(fallbacks_mm=fa, fallbacks_rc=fb,
               has_gap_increase=bool((gaps[1:] > gaps[:-1]).any()))
    if out["step"] is not None:
        j = out["step"] - 1
        candidates = torch.stack([a[j], b[j]])
        d_mm, d_rc = _residuals(features, a[:j], candidates)
        # Keep the Min-Max winner in the numerator under both mappings.
        q, u = (_dpp_quality(scores, c)[candidates].double() for c in maps)
        # Classify the top 5% before flooring. FP32 0.95 lies just below 0.95.
        midranks = calibrate_scores(scores.double(), mode="midrank")[candidates]
        out.update(d2_mm=d_mm, d2_rc=d_rc, ratio_mm=float(q[0]/q[1]),
                   ratio_rc=float(u[0]/u[1]), midrank_mm=float(midranks[0]), midrank_rc=float(midranks[1]))
    return out


BUDGETS = ("0.125", "0.25")


def summarize_mmr(rows):
    """Group MMR disagreements by the last rank of the Min-Max winner's tie group."""
    groups = {key: dict(n=0, higher=0, lower=0, tied=0)
              for key in ("all", "before", "at", "after")}
    lower, exceptions = [], []
    for row in rows:
        a, b, pivot = row["last_mm"], row["last_rc"], row["m_star_emp"]
        region = "before" if a < pivot else "after" if a > pivot else "at"
        direction = "lower" if b > a else "higher" if b < a else "tied"
        for label in ("all", region):
            groups[label]["n"] += 1
            groups[label][direction] += 1
        if (region, direction) not in (("before", "lower"), ("after", "higher")):
            keys = ("id", "m_mm", "m_rc", "last_mm", "last_rc", "m_star_emp", "gap_mm", "gap_rc")
            exceptions.append({key: row[key] for key in keys if key in row})
        if direction == "lower":
            lower.append(row)

    # Condition on the first shift once, then take the median of question-level fractions.
    first_lower = {"n": len(lower)}
    for rho in BUDGETS:
        increased = sum(r[rho]["j_rc"] > r[rho]["j_mm"] for r in lower)
        entry = first_lower[rho] = {
            "both_topk": sum(max(r["m_mm"], r["m_rc"]) <= r[rho]["k"] for r in lower),
            "overlap_increased": increased,
        }
        if lower and "later_steps" in lower[0][rho]:
            fractions = []
            for r in lower:
                item = r[rho]
                steps = item["later_steps"]
                if steps != item["k"] - r["step"] or not 0 <= item["later_higher"] <= steps:
                    raise ValueError("Inconsistent post-disagreement counts")
                if steps:
                    fractions.append(item["later_higher"] / steps)
            entry.update(later_questions=len(fractions),
                         median_higher_pct=100 * median(fractions) if fractions else None,
                         overlap_increased_pct=100 * increased / len(lower))
    return dict(groups=groups, first_lower=first_lower, first_lower_pct=100*len(lower)/len(rows) if rows else None,
                matches=len(rows)-len(exceptions), exceptions=exceptions)


def summarize_dpp(rows):
    """Top 5% uses the normalized midrank threshold, including both endpoints."""
    n = len(rows)
    step2 = sum(r["step"] == 2 for r in rows)
    top5 = sum(min(r["midrank_mm"], r["midrank_rc"]) >= .95 for r in rows)
    result = dict(n=n, step2_count=step2, step2_pct=100*step2/n if n else None,
                  both_top5_count=top5, both_top5_pct=100*top5/n if n else None,
                  with_gap_increase=sum(r["has_gap_increase"] for r in rows),
                  smaller_ratio=sum(r["ratio_rc"] < r["ratio_mm"] for r in rows),
                  lower_rank_larger_residual=sum(r["last_rc"] > r["last_mm"] and r["d2_rc"] > r["d2_mm"]
                                                 for r in rows))
    for rho in BUDGETS:
        drop = [r[rho]["topk_loss"] for r in rows]
        result[rho] = dict(median_topk_loss=median(drop) if drop else None, loss_above_one=sum(x > 1 for x in drop))
    return result


def summarize_traces(rows):
    """Compare shared first disagreements and report any exceptions to prefix coverage."""
    result = {}
    for rule, summarize in (("dpp", summarize_dpp), ("mmr", summarize_mmr)):
        shared = []
        late = absent = 0
        for row in rows:
            item = row[rule]
            n = row["mmr"]["n"]
            if item["n"] != n or any(item[r]["k"] != max(1, round(n * float(r))) for r in BUDGETS):
                raise ValueError(f"Mismatched trace budgets at {row['id']}")
            step = item["step"]
            if step is None:
                absent += 1
            elif not 1 <= step <= item["0.25"]["k"]:
                raise ValueError(f"Invalid disagreement step at {row['id']}")
            elif step > item["0.125"]["k"]:
                late += 1
            else:
                if rule == "mmr" and any("later_steps" not in item[r] for r in BUDGETS):
                    raise ValueError(f"Missing post-disagreement statistics at {row['id']}")
                shared.append(dict(item, id=row["id"]))
        result[rule] = summarize(shared)
        result[rule].update(questions=len(rows), only_at_larger_budget=late, no_disagreement=absent)
    return result
