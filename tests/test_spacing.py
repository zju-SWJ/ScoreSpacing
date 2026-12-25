"""Checks for the paired selection and resampling protocols."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from scorespacing.backbones.common import PrunerConfig, dispatch_visual_selection
from scorespacing.data import extract_query_rows, records_digest
from scorespacing.selectors import select_scope, select_mmr
from scorespacing.spacing import replacement_rate, retained_indices, trace_mmr
from scripts import analyze_interaction as ai
from scorespacing.spacing import summarize_mmr


def test_protocol():
    with TemporaryDirectory() as tmp:
        first, second = Path(tmp)/"a", Path(tmp)/"b"
        first.write_bytes(b"abc")
        second.write_bytes(b"abc")
        row = dict(id="a", question="A?", answers=["yes"], image=str(first))
        fingerprint = records_digest([row])
        row["image"] = str(second)
        assert records_digest([row]) == fingerprint
        second.write_bytes(b"xyz")
        assert records_digest([row]) != fingerprint
        second.unlink()
        with np.testing.assert_raises(FileNotFoundError):
            records_digest([row])

    check = ai.MatchedProtocol().check
    cfg = dict(model_id="A", code_sha256="v1", max_new_tokens=24, data_digest="d1")
    hw = {"device": "one"}
    check("A", "chartqa", cfg, hw)
    check("A", "docvqa", dict(cfg, data_digest="d2"), hw)
    check("B", "chartqa", dict(cfg, model_id="B"), {"device": "two"})
    for field, value in (("model_id", "C"), ("max_new_tokens", 8),
                         ("code_sha256", "v2"), ("data_digest", "changed")):
        with np.testing.assert_raises_regex(ValueError, field):
            check("A", "chartqa", dict(cfg, **{field: value}), hw)
    with np.testing.assert_raises_regex(ValueError, "hardware"):
        check("A", "vqav2_pairs", dict(cfg, data_digest="d3"), {"device": "two"})
    with np.testing.assert_raises_regex(ValueError, "data_digest"):
        check("B", "docvqa", dict(cfg, model_id="B"), {"device": "two"})


def test_replacement():
    first = torch.tensor([2, 3, 6, 9])
    assert replacement_rate(first, first.flip(0)) == 0
    assert replacement_rate(first, torch.tensor([5, 2, 9, 6])) == .25
    assert replacement_rate(first, first + 20) == 1
    for bad in (first[:2], first.new_zeros(4), first.reshape(2, 2)):
        with np.testing.assert_raises(ValueError):
            replacement_rate(first, bad)


def test_retained_indices():
    stats = dict(n_vis_orig=16, n_vis_kept=2, selected=torch.tensor([4, 7]))
    assert retained_indices(stats) == [4, 7]
    runs = {m: [dict(id=0, **dict(stats, selected=[4, 7]))] for m in (*ai.METHODS, "topk")}
    runs["dpp_midrank"][0]["selected"] = [4, 8]
    s = ai.compare_sets(runs, .125)
    assert s["dpp_replaced_pct"] == 50 and s["mmr_replaced_pct"] == 0
    assert s["dpp_midrank"] == 1 / 3 and s["dpp_minmax"] == 1
    runs["dpp_midrank"][0]["selected"] = [8, 8]
    with np.testing.assert_raises(ValueError):
        ai.compare_sets(runs, .125)
    with np.testing.assert_raises(ValueError):
        retained_indices(dict(stats, selected=torch.tensor([1, 16])))


def test_pairing():
    rows = [dict(id=i, pair_id=i//2, pair_answer="yes", pred="no" if i==3 else "yes",
                 n_vis_orig=80, n_vis_kept=10) for i in range(4)]
    runs = {m: rows if i == 0 else rows[::-1] for i,m in enumerate(ai.METHODS)}
    with patch.dict(ai.SIZES, vqav2_pairs=4):
        np.testing.assert_array_equal(ai.paired_units("vqav2_pairs", runs, .125), [[100]*4,[0]*4])
        # All four methods agree on k, but the declared budget is wrong.
        with np.testing.assert_raises_regex(ValueError, "retention budget"):
            ai.paired_units("vqav2_pairs", runs, .25)
        runs[ai.METHODS[1]] = rows[:-1]
        with np.testing.assert_raises(ValueError):
            ai.paired_units("vqav2_pairs", runs, .125)
    cell = ai.bootstrap({ds:np.tile([1.,3.,7.,5.],(i+1,1)) for i,ds in enumerate(ai.SIZES)}, 200)
    changes = ai.mean_absolute_changes({"example__r0.125": cell}, .125)
    assert (changes["mapping"], changes["rule"], changes["point"]) == (4., 2., 2.)
    assert cell["interaction"]["ci95"] == cell["interaction"]["ci995"] == [4., 4.]
    assert cell["supported"] and cell["means"]["dpp_midrank"] == 7.
    # With just 200 draws, the smallest possible two-sided p exceeds .05/30.
    assert not cell["benchmarks"]["docvqa"]["significant"]


def test_image_clusters():
    inputs = {ds: np.array([[0.,0.,1.,0.], [0.,0.,2.,0.], [0.,0.,6.,0.]]) for ds in ai.SIZES}
    singletons = {ds: [0, 1, 2] for ds in ai.SIZES}
    assert ai.bootstrap(inputs, 50) == ai.bootstrap(inputs, 50, clusters=singletons)
    # Draw two clusters of sizes 2 and 1, checking against explicit concatenation.
    draws = []
    groups = {ds: [0, 0, 1] for ds in ai.SIZES}
    ai.bootstrap(inputs, 50, clusters=groups, shared_draws=draws)
    rng = np.random.default_rng(42)
    expected = []
    for ds in ai.SIZES:
        rows = (inputs[ds][:2, 2], inputs[ds][2:, 2])
        expected.append([np.concatenate([rows[i], rows[j]]).mean() for i, j in rng.integers(2, size=(50, 2))])
    np.testing.assert_allclose(draws[0][:, 2], np.mean(expected, axis=0))
    with np.testing.assert_raises_regex(ValueError, "Invalid image clusters"):
        ai.bootstrap(inputs, 50, clusters=dict(groups, chartqa=[0, 1]))


def test_joint_analysis():
    runs = {}
    for i, model in enumerate(ai.MODELS):
        for rho in ai.RATIOS:
            k = round(16 * rho)
            for ds in ai.SIZES:
                group = {}
                for m in (*ai.METHODS, "topk"):
                    winner = m in ("dpp_minmax", "mmr_midrank_a50", "topk")
                    start = 0 if winner else k
                    rows = [dict(id=q, n_vis_orig=16, n_vis_kept=k, selected=list(range(start, start + k)),
                                 pred="yes" if winner else "no", pair_id=q//2, pair_answer="yes",
                                 score=float(winner), dpp_fallbacks=0) for q in range(4)]
                    group[m] = rows[::-1] if i % 2 else rows
                for row in group["topk"]:
                    row["power_law"] = dict(beta=1., r2=.9)
                runs[model, rho, ds] = group
    key = ("qwen25_vl", .125, "docvqa")
    runs[key]["dpp_minmax"][0]["dpp_fallbacks"] = 2
    runs[key]["dpp_midrank"][0]["selected"] = [0, 1]
    with patch.dict(ai.SIZES, {ds: 4 for ds in ai.SIZES}):
        result = ai.analyze(runs, with_sets=True, draws=1500)
        json.dumps(result, allow_nan=False)
        assert result["power_law"]["qwen4"]["chartqa"]["beta"] == 1.
        assert result["reversals"]["total"] == dict(observed=30, significant=30, supported=30)
        assert result["reversals"]["same_direction_on_all"] == 10
        assert result["mean_absolute_changes"]["0.25"]["ci95"] == [0., 0.]
        cell = result["cells"]["qwen25_vl__r0.125"]
        assert cell["fallback"]["interaction_without_fallback"] == -200.
        assert cell["selection"]["dpp_topk_loss"] == {"minimum": 0, "median": 2.}
        assert result["selection_summary"]["opposing_shifts"] == 11
        assert result["selection_summary"]["reversed_leaders"] == 11
        for rows in runs[key].values():
            rows[0]["id"] = 100
        with np.testing.assert_raises_regex(ValueError, "Unmatched questions"):
            ai.analyze(runs, with_sets=True, draws=10)


def test_first_disagreement():
    row = dict(step=2, m_star_emp=4, m_mm=2, last_mm=2, m_rc=5, last_rc=5)
    row["0.125"] = dict(k=4, j_mm=.2, j_rc=.4)
    row["0.25"] = dict(k=8, j_mm=.3, j_rc=.3)
    # Position 3 belongs to a tie ending at the pivot. Its direction is higher.
    higher = dict(row, m_mm=3, last_mm=4, m_rc=2, last_rc=2)
    tied = dict(row, m_mm=3, last_mm=4, m_rc=4, last_rc=4)
    result = summarize_mmr([row, higher, tied])
    assert result["groups"]["at"]["higher"] == 1
    assert result["groups"]["all"]["tied"] == 1 and result["matches"] == 1
    assert result["first_lower"] == {
        "n": 1, "0.125": {"both_topk": 0, "overlap_increased": 1},
        "0.25": {"both_topk": 1, "overlap_increased": 0},
    }


def test_selectors():
    torch.manual_seed(15)
    x, s = torch.randn(128,32), torch.rand(128)**4
    for cal in ("minmax","midrank"):
        assert torch.equal(select_scope(x,s,16,calibration=cal),
                           select_scope(x,s,16,calibration=cal,tensor_index=True))
    trace = trace_mmr(x,s,32)
    cfg = PrunerConfig(method="mmr_midrank_a50", trace_selection=True, keep_ratio=.25)
    keep, _, telemetry = dispatch_visual_selection(cfg,visual_hidden=x,query_scores=s,k=32,
        input_visual_embeds=x,query_embeds=x[:1],fastv_scores=None,dart_normed=None,
        dart_key_states=None,vis_cols=None,text_start=None)
    assert torch.equal(keep,select_mmr(x,s,32)) and telemetry["mmr"] == trace and "dpp" in telemetry
    assert summarize_mmr([trace])["groups"]["all"]["n"] == 1
    tok = SimpleNamespace(decode=lambda ids,**kw: " " if ids[0] == 0 else "word")
    args = ([1,0,2],0,3,tok,[[2]])
    assert extract_query_rows(*args) == [0]
    assert extract_query_rows(*args,trim_whitespace=False) == [0,1]


def test_cache_kwarg_compat():
    from scorespacing.backbones.hooks import _cache_kwarg_name, _make_output_with_past
    from transformers import DynamicCache

    def f_new(hidden_states, cache=None, **kwargs):
        return cache

    def f_mid(hidden_states, past_key_values=None, **kwargs):
        return past_key_values

    def f_old(hidden_states, past_key_value=None, **kwargs):
        return past_key_value

    assert _cache_kwarg_name(f_new) == "cache"
    assert _cache_kwarg_name(f_mid) == "past_key_values"
    assert _cache_kwarg_name(f_old) == "past_key_value"
    dc = DynamicCache()
    out = _make_output_with_past(torch.zeros(1, 2, 4), dc)
    assert out.past_key_values is dc


if __name__ == "__main__":
    test_protocol()
    test_replacement()
    test_pairing()
    test_image_clusters()
    test_joint_analysis()
    test_retained_indices()
    test_first_disagreement()
    test_selectors()
    test_cache_kwarg_compat()
    print("Spacing checks passed")
