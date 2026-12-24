"""Offline checks for the Section 4.2 paired trajectories."""
from copy import deepcopy
from math import isclose, sqrt

import numpy as np
import torch

from scorespacing.selectors import select_dpp, select_mmr, select_topk
from scorespacing.spacing import trace_dpp, trace_mmr
from scorespacing.spacing import summarize_mmr, summarize_traces


def test_example():
    scores = torch.tensor([1., .12, .02, 0.])
    features = torch.tensor([[1., 0., 0.], [.98, sqrt(1-.98**2), 0.],
                             [.8, 0., .6], [1., 0., 0.]])
    d, m = trace_dpp(features, scores, 2), trace_mmr(features, scores, 2)
    assert (d["step"], d["m_mm"], d["m_rc"]) == (2, 2, 3)
    assert (m["step"], m["m_mm"], m["m_rc"], m["m_star_emp"]) == (2, 3, 2, 2)
    assert isclose(d["ratio_mm"], 6., abs_tol=1e-6) and isclose(d["ratio_rc"], 2.)
    assert isclose(d["d2_mm"], 1-.98**2, abs_tol=1e-6)
    assert isclose(d["d2_rc"], 1-.8**2, abs_tol=1e-6)
    assert m["gap_rc"] > m["gap_mm"]

    # Rank 3 of 41 lies exactly at the normalized midrank cutoff.
    d = trace_dpp(torch.cat([features, features[:1].expand(37, -1)]),
                  torch.cat([scores, torch.zeros(37)]), 10)
    assert d["midrank_rc"] == .95


def test_paths():
    rng = torch.Generator().manual_seed(15)
    x, s = torch.randn(128, 32, generator=rng), torch.rand(128, generator=rng)**4
    d, m = trace_dpp(x, s, 32), trace_mmr(x, s, 32)
    for rho, k in (("0.125", 16), ("0.25", 32)):
        top = set(select_topk(s, k).tolist())
        dpp, mmr = [], []
        for mapping in ("minmax", "midrank"):
            path, _ = select_dpp(x, s, 32, calibration=mapping, selection_order=True)
            ids, _ = select_dpp(x, s, k, calibration=mapping)
            assert torch.equal(path[:k].sort().values, ids)
            dpp.append(len(top.intersection(ids.tolist())))
            mmr.append(select_mmr(x, s, k, calibration=mapping, selection_order=True))
        assert d[rho]["topk_loss"] == dpp[0] - dpp[1]
        a, b = mmr
        step = int(torch.where(a != b)[0][0]) + 1
        assert step == m["step"] and m[rho]["later_steps"] == k - step
        assert m[rho]["later_higher"] == int((s[b[step:]] > s[a[step:]]).sum())

    row = dict(id="sample", dpp=d, mmr=m)
    result = summarize_traces([row])
    assert result["dpp"]["smaller_ratio"] == 1
    assert result["mmr"]["first_lower"]["n"] == 1
    bad = deepcopy(row)
    bad["dpp"]["0.25"]["k"] -= 1
    with np.testing.assert_raises(ValueError):
        summarize_traces([bad])


def test_boundaries():
    x, s = torch.ones(32, 1), torch.arange(32).float()
    p, fb = select_dpp(x, s, 8, selection_order=True)
    assert p.tolist() == list(range(31, 23, -1)) and fb == 7
    for trace in (trace_dpp, trace_mmr):
        assert trace(x, s, 8)["step"] is None
        with np.testing.assert_raises(ValueError):
            trace(x, s, 3)
        with np.testing.assert_raises(ValueError):
            trace(x, s.reshape(-1, 1), 8)
        with np.testing.assert_raises(ValueError):
            trace(x, s * float("nan"), 8)

    identical = dict(id="same", dpp=trace_dpp(x, s, 8), mmr=trace_mmr(x, s, 8))
    late = deepcopy(identical)
    late["id"] = "late"
    late["dpp"]["step"] = 6
    summary = summarize_traces([identical, late])
    assert summary["mmr"]["no_disagreement"] == 2
    assert summary["dpp"]["only_at_larger_budget"] == 1
    assert summary["dpp"]["step2_pct"] is None

    # Median of per-question fractions, excluding the first step and the other direction.
    rows = []
    for step, count, rank in ((2, 1, 4), (4, 3, 5), (5, 0, 1)):
        row = dict(step=step, m_mm=2, last_mm=2, m_rc=rank, last_rc=rank, m_star_emp=3)
        for rho, k in (("0.125", 8), ("0.25", 16)):
            row[rho] = dict(k=k, later_steps=k-step, later_higher=count, j_mm=.1, j_rc=.2)
        rows.append(row)
    result = summarize_mmr(rows)
    entry = result["first_lower"]["0.125"]
    assert entry["later_questions"] == 2 and result["matches"] == 2
    assert isclose(entry["median_higher_pct"], 50*(1/6 + 3/4))
    rows[0]["0.125"]["later_higher"] = 7
    with np.testing.assert_raises(ValueError):
        summarize_mmr(rows)


if __name__ == "__main__":
    test_example()
    test_paths()
    test_boundaries()
    print("Trace checks passed")
