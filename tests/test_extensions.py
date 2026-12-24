"""Small CPU fixtures for the held-fixed mapping, rule, weight and layer comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import analyze_extensions as ext
from scripts import verify_results


def test_additional_benchmark_intervals():
    data = {}
    for ds, n in (("textvqa", 5000), ("ai2d", 3088), ("pope", 9000)):
        x = np.arange(n) % 2
        data[ds] = dict(dpp_minmax=x, mmr_minmax_a50=x,
                        dpp_midrank=x * .5, mmr_midrank_a50=x * .5 + .25)
    results = verify_results.additional_benchmarks(data, draws=20)
    for rows in results.values():
        assert rows["minmax"]["ci95"] == [0., 0.]
        assert rows["midrank"]["ci95"] == [-25., -25.]
    data["textvqa"]["dpp_minmax"] = np.zeros(4999)
    with np.testing.assert_raises_regex(ValueError, "dpp_minmax"):
        verify_results.additional_benchmarks(data)


def test_contrasts():
    # The three benchmarks differ in size. Shared resampling cancels the common noise.
    data = {}
    for i, ds in enumerate(ext.SIZES):
        x = np.arange(i + 1, dtype=float)
        data[ds] = dict(dpp_minmax=x, mmr_minmax_a50=x + 1, scope_minmax=x + 8,
                        dpp_midrank=x + 5, mmr_midrank_a50=x + 4, scope_midrank=x + 6)
        data[ds].update({"dpp_power_0.5": x, "mmr_power_0.5": x + 2,
                         "dpp_power_2.0": x + 2, "mmr_power_2.0": x})
    result = ext.summarize(data, ("powers", "scope"), draws=40)
    assert result["powers"]["square_minus_root"] == dict(point=4., ci95=[4., 4.])
    assert result["scope"]["scores"]["dpp_minmax"] == .5
    assert result["scope"]["changes"]["scope"]["point"] == -2.
    assert result["scope"]["lead_reduction"]["dpp"]["ci95"] == [7., 7.]
    assert result["scope"]["lead_reduction"]["mmr"]["point"] == 5.


def test_extensions():
    with TemporaryDirectory() as tmp, patch.dict(ext.SIZES, chartqa=2, docvqa=2, vqav2_pairs=2):
        matched, extra = Path(tmp) / "matched", Path(tmp) / "extensions"
        matched.mkdir()
        extra.mkdir()
        for spec, key in ext.configurations(ext.ANALYSES).items():
            model, layer, method, mapping, alpha = spec
            root = matched if layer == 2 and method in (*ext.METHODS, "topk") else extra
            for ds in ext.SIZES:
                cfg = dict(backbone=model, model_id=model, hardware={"device": "test"},
                           data_digest=ds, max_new_tokens=24, code_sha256="test", dataset=ds,
                           keep_ratio=.125, prune_layer=layer, method=method, calibration=mapping,
                           mmr_alpha=alpha, scope_alpha=1., paper_query_span=model=="qwen25_vl")
                rows = [dict(id=i, n_vis_orig=16, n_vis_kept=2, score=i, pred="yes",
                             pair_id=0, pair_answer=("yes", "no")[i]) for i in (0, 1)]
                path = root / f"{key}_{ds}.json"
                path.write_text(json.dumps(dict(config=cfg, predictions=rows)), encoding="utf-8")
        data, _ = ext.load_scores(matched, extra, ext.ANALYSES)
        result = ext.summarize(data, ext.ANALYSES, draws=20)
        assert result["weights"]["alphas"][2] == .17
        assert result["weights"]["vqav2_pairs"]["minmax"] == [0.] * 9
        assert result["layers"]["4"]["dpp_midrank"]["chartqa"] == 50.
        np.testing.assert_allclose(result["weights"]["mean"]["midrank"], 100 / 3)
        cfg["hardware"] = {"device": "other"}
        path.write_text(json.dumps(dict(config=cfg, predictions=rows)), encoding="utf-8")
        with np.testing.assert_raises_regex(ValueError, "Mismatched evaluation"):
            ext.load_scores(matched, extra, ext.ANALYSES)
        path.unlink()
        with np.testing.assert_raises_regex(ValueError, "Missing"):
            ext.load_scores(matched, extra, ext.ANALYSES)


def test_qwen25_layers_and_sources():
    # FastV and the ordinary scorer both prune at layer 2. Assign different
    # results to every scorer/layer so a collision cannot pass unnoticed.
    analyses = ("qwen25_layers", "score_sources")
    with TemporaryDirectory() as tmp, patch.dict(ext.SIZES, chartqa=2, docvqa=2, vqav2_pairs=2):
        matched, extra = Path(tmp) / "matched", Path(tmp) / "extensions"
        matched.mkdir()
        extra.mkdir()
        cases = [("query", layer, layer / 10) for layer in range(1, 5)]
        cases += [("fastv", 2, .5), ("hawk", 0, .6)]
        for source, layer, score in cases:
            main = source == "query" and layer == 2
            for ds in ext.SIZES:
                for method in ext.METHODS:
                    cfg = dict(backbone="qwen25_vl", model_id="qwen25", model_revision="rev",
                               hardware={"device": "test"}, data_digest=ds, max_new_tokens=24,
                               code_sha256="test", dataset=ds, keep_ratio=.125, prune_layer=layer,
                               method=method, calibration="minmax" if "minmax" in method else "midrank",
                               mmr_alpha=.5 if method.startswith("mmr") else None,
                               paper_query_span=source == "query", mmr_streaming=False)
                    if not main:  # Older matched runs have no explicit scorer field.
                        cfg["score_source"] = source
                    rows = [dict(id=i, n_vis_orig=16, n_vis_kept=2, score=score, pair_id=0,
                                 pair_answer=("yes", "no")[i], pred="yes") for i in (0, 1)]
                    if source == "hawk":
                        rows.reverse()
                    path = (matched if main else extra) / f"{source}_{layer}_{ds}_{method}.json"
                    path.write_text(json.dumps(dict(config=cfg, predictions=rows)), encoding="utf-8")

        data, protocols = ext.load_scores(matched, extra, analyses)
        result = ext.summarize(data, analyses)
        assert protocols["qwen25_vl/chartqa"]["paper_query_span"]
        assert not protocols["qwen25_vl/chartqa/fastv"]["paper_query_span"]
        for source, layer, score in cases:
            group = (result["qwen25_layers"][str(layer)] if source == "query"
                     else result["score_sources"][source])
            for method in ext.METHODS:
                assert group[method]["chartqa"] == score * 100
                assert group[method]["vqav2_pairs"] == 0.
                np.testing.assert_allclose(group[method]["mean"], score * 200 / 3)
        for analysis in analyses:
            single, _ = ext.load_scores(matched, extra, [analysis])
            assert ext.summarize(single, [analysis]) == {analysis: result[analysis]}
        output = Path(tmp) / "report.json"
        with patch("sys.argv", ["analyze_extensions.py", "--matched", str(matched),
                                "--extensions", str(extra), "--analyses", *analyses, "--output", str(output)]):
            ext.main()
        assert json.loads(output.read_text(encoding="utf-8")) == dict(result, protocol=protocols)

        # Alter just one HAWK run and require all agreement checks to fail closed.
        path = extra / "hawk_0_vqav2_pairs_mmr_midrank_a50.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        cfg, rows = original["config"], original["predictions"]
        for config_delta, row_delta, message in (
            ({"prune_layer": 2}, {}, "Missing"),
            ({"score_source": "query"}, {}, "Missing"),
            ({"mmr_alpha": .4}, {}, "Missing"),
            ({"paper_query_span": True}, {}, "Unexpected evaluation protocol"),
            ({"mmr_streaming": True}, {}, "Unexpected evaluation protocol"),
            ({"code_sha256": "changed"}, {}, "code_sha256"),
            ({"data_digest": "other"}, {}, "data_digest"),
            ({"model_revision": "other"}, {}, "model_revision"),
            ({"hardware": {"device": "other"}}, {}, "hardware"),
            ({}, {"id": 55}, "Mismatched question IDs"),
            ({}, {"n_vis_kept": 1}, "Token count mismatch"),
            ({}, {"pair_id": 1}, "Pair mismatch"),
        ):
            doc = dict(config={**cfg, **config_delta}, predictions=[{**rows[0], **row_delta}, rows[1]])
            path.write_text(json.dumps(doc), encoding="utf-8")
            with np.testing.assert_raises_regex(ValueError, message):
                ext.load_scores(matched, extra, analyses)
        path.write_text(json.dumps(original), encoding="utf-8")
        # A FastV run at the same layer cannot substitute for a missing query run.
        (matched / "query_2_chartqa_dpp_minmax.json").unlink()
        with np.testing.assert_raises_regex(ValueError, "Missing"):
            ext.load_scores(matched, extra, ["qwen25_layers"])


if __name__ == "__main__":
    test_additional_benchmark_intervals()
    test_contrasts()
    test_extensions()
    test_qwen25_layers_and_sources()
    print("Extension checks passed")
