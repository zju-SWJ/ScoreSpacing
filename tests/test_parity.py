"""Checks for the paper’s score mappings, image selectors, and evaluation protocol."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scorespacing.backbones.common import (
    PrunerConfig,
    dispatch_visual_selection,
)
from scorespacing.calibrate import (
    calibrate_scores,
    canonical_calibration_name,
    fit_power_law,
    midrank01,
    minmax01,
)
from scorespacing.data import load_records
from scorespacing.metrics import (
    eval_chartqa_relaxed,
    eval_docvqa_anls,
    eval_vqav2_single,
    norm_vqa_answer,
    summarize_vqav2_pairs,
)
from scorespacing.provenance import (
    assert_same_hardware_provenance,
    check_directory_hardware_consistency,
    check_hardware_compatibility,
    collect_hardware_provenance,
    resolve_model_attn_impl,
)
from scorespacing.selectors import (
    CUDAGraphDPPSolver,
    select_agilepruner,
    select_cdpruner_l0,
    select_dart,
    select_divprune,
    select_dpp,
    select_mmr,
    select_topk,
    solve_dpp_branchfree,
)


def _reference_dpp_greedy(kernel: torch.Tensor, quality: torch.Tensor, k: int, tau: float = 1e-10) -> tuple[torch.Tensor, int]:
    """Simple scalar-branch reference greedy Cholesky DPP for parity verification."""
    n = kernel.shape[0]
    di2 = torch.diagonal(kernel).float().clone()
    cis = torch.zeros((k, n), dtype=torch.float32)
    chosen = torch.zeros(n, dtype=torch.bool)
    selected = []
    fallbacks = 0
    for t in range(k):
        masked = di2.masked_fill(chosen, -torch.inf)
        best = int(torch.argmax(masked).item())
        best_val = float(masked[best].item())
        if not math.isfinite(best_val) or best_val <= tau:
            fallbacks += 1
            best = int(torch.argmax(quality.float().masked_fill(chosen, -torch.inf)).item())
            selected.append(best)
            chosen[best] = True
            di2[best] = -torch.inf
            continue
        selected.append(best)
        chosen[best] = True
        di2[best] = -torch.inf
        if t + 1 < k:
            eis = kernel[best].float()
            if t > 0:
                eis = eis - torch.mv(cis[:t].T, cis[:t, best])
            eis = eis / math.sqrt(best_val)
            cis[t] = eis
            di2 = (di2 - eis.square()).clamp_min(0.0)
    return torch.tensor(sorted(selected), dtype=torch.long), fallbacks


def test_power_law():
    ranks = torch.arange(1, 257, dtype=torch.float32)
    for beta in (.5, 1., 1.7):
        fit = fit_power_law((.03 * ranks.pow(-beta)).flip(0))
        assert abs(fit["beta"] - beta) < 1e-6 and fit["r2"] > .999999
    for scores in (torch.ones(8), torch.zeros(8), ranks[:3]):
        assert fit_power_law(scores) == {"beta": 0., "r2": 0.}
    for invalid in (torch.empty(0), -ranks, ranks[:, None], ranks * float("inf")):
        with np.testing.assert_raises(ValueError):
            fit_power_law(invalid)


def test_parameterized_calibrations_and_edge_cases():
    """Check rank invariance, ties, extreme inputs, and exponent validation."""
    a = torch.tensor([0.001, 0.02, 0.05, 1.3, 42.0])
    assert torch.allclose(midrank01(a), midrank01(torch.log(a)))
    assert torch.allclose(midrank01(a), midrank01(a.pow(4)))
    assert torch.allclose(midrank01(torch.ones(5)), torch.full((5,), 0.5))
    assert torch.allclose(midrank01(torch.tensor([3.14])), torch.tensor([0.0]))
    assert torch.allclose(minmax01(torch.ones(5)), torch.zeros(5))

    # FP64 precision preservation
    fp64 = torch.tensor([1.0, 1.0 + 1e-10, 1.0 + 2e-10], dtype=torch.float64)
    u64 = midrank01(fp64)
    mm64 = minmax01(fp64)
    assert u64.dtype == torch.float64 and mm64.dtype == torch.float64
    assert torch.allclose(u64, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))
    assert torch.allclose(mm64, torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))
    assert torch.allclose(
        minmax01(torch.tensor([1.0, 1.0 + 1e-13], dtype=torch.float64)),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
    )

    # Empty tensor (N=0) returns empty cleanly; NaN/Inf fail fast with ValueError
    empty_t = torch.empty(0, dtype=torch.float32)
    assert minmax01(empty_t).numel() == 0 and midrank01(empty_t).numel() == 0
    for mode in ("minmax", "midrank", "rank_power:0.5", "rank_power:2"):
        assert calibrate_scores(empty_t, mode=mode).numel() == 0
    for bad_t in (torch.tensor([1.0, float("nan"), 2.0]), torch.tensor([1.0, float("inf"), 2.0])):
        for fn in (minmax01, midrank01, lambda t: calibrate_scores(t, "midrank")):
            try:
                fn(bad_t)
                raise AssertionError("Expected ValueError on non-finite relevance scores")
            except ValueError:
                pass

    for power in (0.5, 1.0, 2.0):
        assert torch.allclose(calibrate_scores(a, f"rank_power:{power}"), midrank01(a).pow(power))
    for bad_spec in ("rank_power:0", "rank_power:-0.5", "rank_power:nan", "rank_power:inf", "midrank:1.0", "unknown_cal"):
        try:
            canonical_calibration_name(bad_spec)
            raise AssertionError(f"Expected ValueError for {bad_spec!r}")
        except ValueError:
            pass

    for mode in ("minmax", "midrank", "rank_power:0.5", "rank_power:2"):
        out_const = calibrate_scores(torch.ones(8), mode=mode)
        out_single = calibrate_scores(torch.tensor([2.5]), mode=mode)
        assert torch.isfinite(out_const).all() and torch.isfinite(out_single).all()


def test_four_token_example():
    """Section 3.4 uses one-based token labels, so add one to the returned indices."""
    scores = torch.tensor([1.0, 0.12, 0.02, 0.0])
    features = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.98, math.sqrt(1.0 - 0.98**2), 0.0],
        [0.80, 0.0, 0.60],
        [1.0, 0.0, 0.0],
    ])
    for mapping, dpp_second, mmr_second in (("minmax", 2, 3), ("midrank", 3, 2)):
        dpp, fallbacks = select_dpp(features, scores, 2, calibration=mapping)
        mmr = select_mmr(features, scores, 2, calibration=mapping)
        assert fallbacks == 0
        assert (dpp + 1).tolist() == [1, dpp_second]
        assert (mmr + 1).tolist() == [1, mmr_second]


def test_selectors_and_cuda_graph_eager_fallback_parity():
    torch.manual_seed(0)
    n, d, k = 80, 32, 10
    feats = torch.randn(n, d)
    scores = torch.exp(torch.randn(n) * 2.0)

    for sel in (
        select_topk(scores, k),
        select_divprune(feats, k),
        select_agilepruner(feats, scores, k),
    ):
        assert sel.shape == (k,) and sel.unique().numel() == k
        assert torch.equal(sel, sel.sort().values)

    # Zero-token budgets and MMR at full diversity weight
    assert select_topk(scores, 0).shape == (0,)
    assert select_divprune(feats, 0).shape == (0,)
    assert select_agilepruner(feats, scores, 0).shape == (0,)
    assert select_mmr(feats, scores, 0, alpha=0.50).shape == (0,)
    sel_dpp0, fb0 = select_dpp(feats, scores, 0, calibration="midrank")
    assert sel_dpp0.shape == (0,) and fb0 == 0
    sel_cdp0, fb_cdp0 = select_cdpruner_l0(feats, feats[:4], 0)
    assert sel_cdp0.shape == (0,) and fb_cdp0 == 0
    mmr_a1 = select_mmr(feats, scores, k, alpha=1.0, calibration="midrank")
    assert mmr_a1.shape == (k,) and mmr_a1.unique().numel() == k
    assert PrunerConfig(method="mmr_custom", keep_ratio=0.25, mmr_alpha=1.0).effective_mmr_alpha() == 1.0

    # Both solver paths must match the reference greedy DPP.
    norm_f = F.normalize(feats.float(), dim=-1)
    q = calibrate_scores(scores, "midrank").clamp_min(1e-6)
    w = norm_f * q[:, None]
    kernel = w @ w.T
    ref_sel, ref_fb = _reference_dpp_greedy(kernel, q, k)
    bf_sel, bf_fb = solve_dpp_branchfree(kernel, q, k)
    assert torch.equal(bf_sel, ref_sel) and int(bf_fb.item()) == ref_fb == 0

    solver = CUDAGraphDPPSolver(max_cached=4, min_hits=2)
    for _ in range(3):
        g_sel, g_fb = select_dpp(feats, scores, k, calibration="midrank", solver=solver)
        assert torch.equal(g_sel, ref_sel) and g_fb == 0
    assert solver.eager_calls == 3 and solver.replays == 0 and solver.captures == 0
    solver.reset()
    assert solver.eager_calls == 0

    # Rank-deficient kernel fallback parity (exact rank-3 orthogonal basis with k=8 -> 5 fallbacks)
    low_f = torch.eye(3).repeat(10, 1)
    low_q = calibrate_scores(scores[:30], "midrank").clamp_min(1e-6)
    low_w = low_f * low_q[:, None]
    low_k = low_w @ low_w.T
    ref_lr_sel, ref_lr_fb = _reference_dpp_greedy(low_k, low_q, 8)
    bf_lr_sel, bf_lr_fb = solve_dpp_branchfree(low_k, low_q, 8)
    assert ref_lr_fb == 5
    assert torch.equal(bf_lr_sel, ref_lr_sel) and int(bf_lr_fb.item()) == ref_lr_fb

    # Constant vector under minmax must not trigger spurious fallbacks
    _, fb_const = select_dpp(feats, torch.ones(n), k, calibration="minmax")
    assert fb_const == 0

    cd_sel, cd_fb = select_cdpruner_l0(feats, torch.randn(5, d), k, pre_eps_norm=True, solver=solver)
    assert cd_sel.shape == (k,) and cd_sel.unique().numel() == k and cd_fb == 0

    mmr_dense = select_mmr(feats, scores, k, alpha=0.50, calibration="midrank", streaming=False)
    mmr_stream = select_mmr(feats, scores, k, alpha=0.50, calibration="midrank", streaming=True)
    assert torch.equal(mmr_dense, mmr_stream)

    dart_sel = select_dart(torch.randn(1, 96, d), torch.randn(1, 4, 96, 8), torch.arange(4, 4 + n), 4 + n, k)
    assert dart_sel.shape == (k,) and dart_sel.unique().numel() == k


def test_mmr_full_selection_order():
    # Tokens 2 and 0 are identical. Diversity makes token 1 the second choice.
    features = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
    scores = torch.tensor([2., 1., 3.])
    for streaming in (False, True):
        for mapping in ("minmax", "midrank"):
            for alpha, expected in ((0., [2, 0, 1]), (.5, [2, 1, 0]), (1., [2, 1, 0])):
                options = dict(streaming=streaming, calibration=mapping, alpha=alpha)
                for k in (0, 1, 2, 3, 4):
                    order = select_mmr(features, scores, k, selection_order=True, **options)
                    assert order.tolist() == expected[:k]
                    assert select_mmr(features, scores, k, **options).tolist() == sorted(expected[:k])


def test_config_validation_and_pair_safe_limit():
    cfg_ok = PrunerConfig(method="dpp_minmax", keep_ratio=0.125, prune_layer=2)
    cfg_ok.validate(num_layers=28)
    assert cfg_ok.effective_calibration() == "minmax"
    assert cfg_ok.effective_mmr_alpha() is None

    cfg_custom = PrunerConfig(method="dpp_custom", keep_ratio=0.125, prune_layer=2, calibration="rank_power:0.5")
    cfg_custom.validate(num_layers=28)
    assert cfg_custom.effective_calibration() == "rank_power:0.5"

    for bad_layer in (-1, 0, 28, 99):
        try:
            PrunerConfig(method="dpp_midrank", keep_ratio=0.125, prune_layer=bad_layer).validate(num_layers=28)
            raise AssertionError(f"Expected ValueError for prune_layer={bad_layer}")
        except ValueError:
            pass

    try:
        PrunerConfig(method="dart", keep_ratio=0.125, prune_layer=0).validate(num_layers=28)
        raise AssertionError("Expected ValueError for dart at prune_layer=0")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "vqav2_pairs"
        root.mkdir()
        recs = [
            {"id": "q1", "pair_id": 10, "image": "a.jpg", "question": "q", "answers": ["yes"]},
            {"id": "q_orphan", "pair_id": 99, "image": "o.jpg", "question": "q", "answers": ["no"]},
            {"id": "q2", "pair_id": 10, "image": "b.jpg", "question": "q", "answers": ["no"]},
            {"id": "q3", "pair_id": 20, "image": "c.jpg", "question": "q", "answers": ["1"]},
            {"id": "q4", "pair_id": 20, "image": "d.jpg", "question": "q", "answers": ["2"]},
        ]
        (root / "meta.json").write_text(json.dumps(recs), encoding="utf-8")
        loaded, _, _ = load_records(Path(td), "vqav2_pairs", limit=2)
        assert [r["id"] for r in loaded] == ["q1", "q2"]


def test_metrics_upstream_sanity():
    assert eval_chartqa_relaxed("96", ["96"]) == 1.0
    assert eval_chartqa_relaxed("100", ["96"]) == 1.0  # within 5%
    assert eval_chartqa_relaxed("50%", ["0.5"]) == 1.0
    assert eval_chartqa_relaxed("50", ["50%"]) == 0.0  # strict Pix2Struct
    assert eval_chartqa_relaxed("0.0", ["0"]) == 0.0  # upstream checks truthy t_float
    assert eval_chartqa_relaxed("0", ["0"]) == 1.0
    assert eval_docvqa_anls("The answer is: Hello World", ["hello world"]) == 1.0
    assert norm_vqa_answer("-1") == "-1" and norm_vqa_answer("-1") != norm_vqa_answer("1")
    assert eval_vqav2_single("cat", ["cat"] + ["dog"] * 9) == 0.3
    assert eval_vqav2_single("dog", ["Answer: dog"] * 10) == 0.0  # gold not prefix-stripped
    pair_res = summarize_vqav2_pairs([
        {"pair_id": 1, "pred": "yes", "pair_answer": "yes"},
        {"pair_id": 1, "pred": "yes", "pair_answer": "no"},
        {"pair_id": 2, "pred": "2", "pair_answer": "2"},
        {"pair_id": 2, "pred": "3", "pair_answer": "3"},
        {"pair_id": 3, "pred": "", "pair_answer": "yes"},
        {"pair_id": 3, "pred": "", "pair_answer": "no"},
    ])
    assert pair_res["n_pairs"] == 3 and abs(pair_res["pair_acc"] - 33.33) < 0.02 and abs(pair_res["collapse_rate"] - 33.33) < 0.02


def test_hardware_provenance_and_cross_gpu_guards():
    hw_a100_40g = {
        "device_type": "cuda",
        "gpu_name": "NVIDIA A100-SXM4",
        "gpu_arch_sm": "sm_80",
        "gpu_vram_mb": 40960,
        "cuda_version": "12.4",
        "cudnn_version": 90100,
        "torch_version": "2.5.1+cu124",
        "transformers_version": "4.51.3",
        "dtype": "torch.bfloat16",
        "attn_impl": "sdpa",
    }
    hw_a100_80g = {**hw_a100_40g, "gpu_vram_mb": 81920}
    hw_4090 = {
        **hw_a100_40g,
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "gpu_arch_sm": "sm_89",
        "gpu_vram_mb": 24564,
    }
    hw_3090 = {
        **hw_4090,
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "gpu_arch_sm": "sm_86",
    }

    # Live collector returns privacy-clean fields
    live = collect_hardware_provenance("cpu", dtype=torch.bfloat16, attn_impl="sdpa")
    assert live["device_type"] == "cpu" and live["gpu_name"] is None
    assert live["dtype"] == "torch.bfloat16" and live["attn_impl"] == "sdpa"

    # Same GPU architecture with different VRAM size passes default check, fails strict_vram
    assert check_hardware_compatibility(hw_a100_40g, hw_a100_80g) == []
    assert assert_same_hardware_provenance(hw_a100_40g, hw_a100_80g) == []
    assert check_hardware_compatibility(hw_a100_40g, hw_a100_80g, strict_vram=True) != []

    # Cross-architecture (3090 vs 4090) fails fast by default, passes with logged mismatches when overridden
    mismatches = check_hardware_compatibility(hw_4090, hw_3090)
    assert any("gpu_name" in m for m in mismatches) and any("gpu_arch_sm" in m for m in mismatches)
    try:
        assert_same_hardware_provenance(hw_4090, hw_3090, allow_cross_gpu=False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError on RTX 4090 vs RTX 3090 mismatch")
    override = assert_same_hardware_provenance(hw_4090, hw_3090, allow_cross_gpu=True)
    assert len(override) >= 2

    # Missing provenance on one side fails fast unless explicitly overridden
    try:
        assert_same_hardware_provenance(None, hw_4090, allow_cross_gpu=False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when one side lacks hardware provenance")

    # Directory-level sibling guard catches cross-GPU contamination in same output dir
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        (out_dir / "qwen25_vl_chartqa_dpp_minmax.json").write_text(
            json.dumps({"config": {"hardware": hw_a100_40g}}), encoding="utf-8"
        )
        assert check_directory_hardware_consistency(out_dir, hw_a100_80g) == []
        try:
            check_directory_hardware_consistency(out_dir, hw_3090, allow_cross_gpu=False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected directory guard to reject cross-GPU sibling")
        ov = check_directory_hardware_consistency(out_dir, hw_3090, allow_cross_gpu=True)
        assert len(ov) == 1

    # Directory guard catches legacy config.protocol.gpu files in an ISOLATED dir (no modern files!)
    with tempfile.TemporaryDirectory() as td_leg:
        leg_dir = Path(td_leg)
        (leg_dir / "legacy_4090.json").write_text(
            json.dumps({"config": {"protocol": {"gpu": "NVIDIA GeForce RTX 4090", "torch": "2.5.1+cu124", "transformers": "4.51.3"}}}),
            encoding="utf-8",
        )
        try:
            check_directory_hardware_consistency(leg_dir, hw_3090, allow_cross_gpu=False)
        except RuntimeError as exc:
            assert "legacy_4090.json" in str(exc), f"Expected legacy_4090.json in error, got: {exc}"
        else:
            raise AssertionError("Expected isolated directory guard to catch legacy config.protocol.gpu mismatch")

    # Directory guard strict_missing catches missing-hardware sibling in an ISOLATED dir
    with tempfile.TemporaryDirectory() as td_miss:
        miss_dir = Path(td_miss)
        (miss_dir / "no_hw_file.json").write_text(json.dumps({"config": {"method": "topk"}}), encoding="utf-8")
        try:
            check_directory_hardware_consistency(miss_dir, hw_3090, strict_missing=True, allow_cross_gpu=False)
        except RuntimeError as exc:
            assert "no_hw_file.json" in str(exc), f"Expected no_hw_file.json in error, got: {exc}"
        else:
            raise AssertionError("Expected strict_missing=True to reject missing-hardware sibling")

    # resolve_model_attn_impl resolves nested InternVL-style language_model.config when top-level is None
    class _Cfg:
        def __init__(self, impl):
            self._attn_implementation = impl

    class _DummyInternVL:
        config = _Cfg(None)

        class language_model:
            config = _Cfg("sdpa")

    assert resolve_model_attn_impl(_DummyInternVL()) == "sdpa"


def test_qwen4_moe_helpers():
    from scorespacing.backbones.qwen4_moe import (
        QWEN4_SUPPORTED_METHODS,
        decode_qwen4_answer,
        detect_first_full_attn_layer,
        get_layer_types,
        slice_seq_dim,
    )

    class _LinLayer:
        linear_attn = object()

    class _FullLayer:
        self_attn = object()

    class _Cfg:
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"]

    class _HybridLLM:
        config = _Cfg()
        layers = [_LinLayer(), _LinLayer(), _LinLayer(), _FullLayer()]

    assert get_layer_types(_HybridLLM()) == _Cfg.layer_types
    assert detect_first_full_attn_layer(_HybridLLM()) == 3

    class _FallbackLLM:
        config = None
        layers = [_LinLayer(), _FullLayer()]

    assert get_layer_types(_FallbackLLM()) == ["linear_attention", "indexed_attention"]
    assert detect_first_full_attn_layer(_FallbackLLM()) == 1

    class _NoFullLLM:
        config = None
        layers = [_LinLayer(), _LinLayer()]

    try:
        detect_first_full_attn_layer(_NoFullLLM())
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when no full/indexed attention layer exists")

    # Sequence slicing across 1D/2D/3D tensors and nested tuples
    keep = torch.tensor([0, 2, 4], dtype=torch.long)
    t1 = torch.arange(6)
    t2 = torch.arange(12).view(2, 6)
    t3 = torch.arange(24).view(1, 6, 4)
    s1, s2, s3 = slice_seq_dim((t1, t2, t3), keep, orig_len=6)
    assert torch.equal(s1, torch.tensor([0, 2, 4]))
    assert s2.shape == (2, 3) and s3.shape == (1, 3, 4)
    assert torch.equal(s3[0, 1], t3[0, 2])

    # Direct vs Thinking answer decoding (including truncated unclosed reasoning)
    class _StrTok:
        all_special_tokens = ["<|im_end|>"]

        def __init__(self, with_special: str, clean: str):
            self._ws = with_special
            self._cl = clean

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return self._cl if skip_special_tokens else self._ws

    dummy_ids = torch.zeros((1, 10), dtype=torch.long)
    ans_dir, think_dir = decode_qwen4_answer(_StrTok("42<|im_end|>", "42"), dummy_ids, 4)
    assert ans_dir == "42" and think_dir is False

    ans_closed, think_closed = decode_qwen4_answer(
        _StrTok("<think>step 1</think>\n42<|im_end|>", "step 1\n42"), dummy_ids, 4
    )
    assert ans_closed == "42" and think_closed is True

    ans_orphan, think_orphan = decode_qwen4_answer(
        _StrTok("reasoning without open tag</think> 7.5<|im_end|>", "7.5"), dummy_ids, 4
    )
    assert ans_orphan == "7.5" and think_orphan is True

    assert {"full", "divprune", "topk", "dpp_minmax", "dpp_midrank", "mmr_minmax_a50", "mmr_midrank_a50"}.issubset(
        set(QWEN4_SUPPORTED_METHODS)
    )


def test_prepare_data_and_script_helpers():
    from PIL import Image
    from scorespacing.data import fingerprint_ids, records_digest
    from scripts.eval_image import build_eval_output_tag, merge_summary_rows
    from scripts.eval_qwen4_moe import (
        _build_arg_parser,
        _build_qwen4_eval_tag,
        _checkpoint_lock,
        _load_or_init_qwen4_summary,
        _open_and_resume_qwen4_jsonl,
    )
    from scripts.prepare_data import (
        DEFAULT_LOCKED_VQAV2_PAIRS,
        _is_valid_image_file,
        filter_vqav2_complementary_pairs,
        prepare_vqav2_pairs,
    )

    # Verify shipped locked 2,000-pair VQAv2 manifest matches paper stratification (800/600/600)
    locked_payload = json.loads(DEFAULT_LOCKED_VQAV2_PAIRS.read_text(encoding="utf-8"))
    assert locked_payload["num_pairs"] == 2000 and len(locked_payload["pairs"]) == 2000
    locked_counts = {t: sum(1 for _, _, x in locked_payload["pairs"] if x == t) for t in ("other", "number", "yes/no")}
    assert locked_counts == {"other": 800, "number": 600, "yes/no": 600}

    # VQAv2 complementary pair filtering (same-answer & low-agreement exclusion + 40/30/30 stratification)
    raw_pairs = []
    q_map = {}
    a_map = {}
    qid = 1
    for atype, n_pairs in (("other", 8), ("number", 7), ("yes/no", 7)):
        for i in range(n_pairs):
            q1, q2 = qid, qid + 1
            qid += 2
            raw_pairs.append([q1, q2])
            q_map[q1] = {"image_id": q1 * 10, "question": f"What is {atype} {i}?"}
            q_map[q2] = {"image_id": q2 * 10, "question": f"What is {atype} {i}?"}
            ans1 = "yes" if atype == "yes/no" else (str(i) if atype == "number" else f"cat_{i}")
            ans2 = "no" if atype == "yes/no" else (str(i + 1) if atype == "number" else f"dog_{i}")
            a_map[q1] = {"multiple_choice_answer": ans1, "answer_type": atype, "answers": [{"answer": ans1}] * 10}
            a_map[q2] = {"multiple_choice_answer": ans2, "answer_type": atype, "answers": [{"answer": ans2}] * 10}
    # Add invalid pair (same normalized answer) and low-agreement pair (<7)
    raw_pairs.append([901, 902])
    q_map[901] = {"image_id": 9010, "question": "Same?"}
    q_map[902] = {"image_id": 9020, "question": "Same?"}
    a_map[901] = {"multiple_choice_answer": "the dog", "answer_type": "other", "answers": [{"answer": "the dog"}] * 10}
    a_map[902] = {"multiple_choice_answer": "dog", "answer_type": "other", "answers": [{"answer": "dog"}] * 10}
    raw_pairs.append([903, 904])
    q_map[903] = {"image_id": 9030, "question": "Low?"}
    q_map[904] = {"image_id": 9040, "question": "Low?"}
    a_map[903] = {"multiple_choice_answer": "red", "answer_type": "other", "answers": [{"answer": "red"}] * 5 + [{"answer": "blue"}] * 5}
    a_map[904] = {"multiple_choice_answer": "green", "answer_type": "other", "answers": [{"answer": "green"}] * 10}

    chosen_a = filter_vqav2_complementary_pairs(raw_pairs, q_map, a_map, num_pairs=10, seed=42)
    chosen_b = filter_vqav2_complementary_pairs(raw_pairs, q_map, a_map, num_pairs=10, seed=42)
    assert chosen_a == chosen_b and len(chosen_a) == 10
    assert all(q1 not in {901, 903} and q2 not in {902, 904} for q1, q2, _ in chosen_a)
    counts = {t: sum(1 for _, _, x in chosen_a if x == t) for t in ("other", "number", "yes/no")}
    assert counts == {"other": 4, "number": 3, "yes/no": 3}, f"Unexpected stratification: {counts}"

    # End-to-end prepare_vqav2_pairs: corrupt >1000B file rejected, missing COCO fails fast, seed 42 vs 43 differ
    with tempfile.TemporaryDirectory() as td_vqa:
        raw_dir = Path(td_vqa) / "raw"
        coco_dir = Path(td_vqa) / "coco"
        raw_dir.mkdir()
        coco_dir.mkdir()
        (raw_dir / "v2_mscoco_val2014_complementary_pairs.json").write_text(json.dumps(raw_pairs), encoding="utf-8")
        (raw_dir / "v2_OpenEnded_mscoco_val2014_questions.json").write_text(
            json.dumps({"questions": [{"question_id": k, **v} for k, v in q_map.items()]}), encoding="utf-8"
        )
        (raw_dir / "v2_mscoco_val2014_annotations.json").write_text(
            json.dumps({"annotations": [{"question_id": k, **v} for k, v in a_map.items()]}), encoding="utf-8"
        )
        # Corrupt & truncated (>1000B) JPEG files MUST be rejected
        bad_jpg = coco_dir / "corrupt.jpg"
        bad_jpg.write_bytes(b"not-a-jpeg" * 200)
        assert not _is_valid_image_file(bad_jpg)
        # Missing locked pairs file MUST fail fast (never silently resample)
        try:
            prepare_vqav2_pairs(
                Path(td_vqa) / "out_nolock",
                vqav2_raw_dir=raw_dir,
                coco_dir=coco_dir,
                locked_pairs_file=Path(td_vqa) / "does_not_exist.json",
                resample=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Expected prepare_vqav2_pairs to fail fast when locked_pairs_file is missing")
        # Missing COCO images MUST raise RuntimeError
        try:
            prepare_vqav2_pairs(
                Path(td_vqa) / "out_miss", vqav2_raw_dir=raw_dir, coco_dir=coco_dir, num_pairs=10, seed=42, resample=True
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected prepare_vqav2_pairs to fail fast when COCO images are missing")

        # Populate real valid JPEGs (>1000 bytes), check truncated JPEG rejected, and confirm seed 42 vs seed 43 differ
        import numpy as np
        src_img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        sample_jpg = Path(td_vqa) / "valid.jpg"
        src_img.save(sample_jpg, format="JPEG", quality=95)
        jpg_bytes = sample_jpg.read_bytes()
        assert len(jpg_bytes) > 4000
        trunc_jpg = Path(td_vqa) / "trunc.jpg"
        trunc_jpg.write_bytes(jpg_bytes[:2048])
        assert not _is_valid_image_file(trunc_jpg), "Truncated JPEG must fail full decode validation"
        for v in q_map.values():
            (coco_dir / f"COCO_val2014_{v['image_id']:012d}.jpg").write_bytes(jpg_bytes)
        out42 = Path(td_vqa) / "out42"
        out43 = Path(td_vqa) / "out43"
        prepare_vqav2_pairs(out42, vqav2_raw_dir=raw_dir, coco_dir=coco_dir, num_pairs=10, seed=42, resample=True)
        prepare_vqav2_pairs(out43, vqav2_raw_dir=raw_dir, coco_dir=coco_dir, num_pairs=10, seed=43, resample=True)
        recs42 = json.loads((out42 / "vqav2_pairs" / "meta.json").read_text(encoding="utf-8"))
        recs43 = json.loads((out43 / "vqav2_pairs" / "meta.json").read_text(encoding="utf-8"))
        assert len(recs42) == 20 and len(recs43) == 20
        assert recs42[0]["id"] == "vqav2_p0000_A" and recs42[0]["pair_id"] == "pair_0000"
        assert recs42[1]["id"] == "vqav2_p0000_B" and recs42[1]["pair_id"] == "pair_0000"
        assert [r["question_id"] for r in recs42] != [r["question_id"] for r in recs43]
        from scorespacing.data import fingerprint_records

        _, _, fp42 = load_records(out42, "vqav2_pairs", limit=0)
        _, _, fp43 = load_records(out43, "vqav2_pairs", limit=0)
        assert fp42 == fingerprint_records(recs42) and fp43 == fingerprint_records(recs43)
        assert fp42 != fp43, "Resampled VQAv2 sets with different seeds must produce distinct data fingerprints"

    # eval_image output tag disambiguation & mixed-model/legacy summary guard
    t_full = build_eval_output_tag("qwen25_vl", "chartqa", "dpp_midrank", 0.125, 2, use_cuda_graph=True)
    t_alt = build_eval_output_tag("qwen25_vl", "chartqa", "dpp_midrank", 0.125, 2, model_id="org/custom-ckpt", use_cuda_graph=True)
    t_lim = build_eval_output_tag("qwen25_vl", "chartqa", "dpp_midrank", 0.125, 2, use_cuda_graph=True, limit=50)
    t_tok = build_eval_output_tag("qwen25_vl", "chartqa", "dpp_midrank", 0.125, 2, use_cuda_graph=True, max_new_tokens=64)
    assert t_full != t_alt and "_m-" in t_alt
    assert t_full != t_lim and t_lim.endswith("_lim50")
    assert t_full != t_tok and t_tok.endswith("_tok64")

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "summary_qwen25_vl_chartqa.json"
        sp.write_text(
            json.dumps({
                "rows": [
                    {"tag": "a", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "data_fingerprint": "fp1", "n": 10},
                    {"tag": "b", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "data_fingerprint": "fp1", "n": 20},
                ]
            }),
            encoding="utf-8",
        )
        merged = merge_summary_rows(
            sp,
            [
                {"tag": "b", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "data_fingerprint": "fp1", "n": 25},
                {"tag": "c", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "data_fingerprint": "fp1", "n": 30},
            ],
        )["rows"]
        assert [r["tag"] for r in merged] == ["a", "b", "c"] and merged[1]["n"] == 25
        try:
            merge_summary_rows(sp, [{"tag": "d", "model_id": "other/model", "data_fingerprint": "fp1", "n": 10}])
        except ValueError:
            pass
        else:
            raise AssertionError("Expected merge_summary_rows to reject mixed model_id")

        # Legacy summary row missing model_id MUST inspect sibling prediction JSON and reject model mismatch!
        sp_leg = Path(td) / "summary_legacy.json"
        (Path(td) / "legacy_tag.json").write_text(
            json.dumps({"config": {"model_id": "org/custom-model", "fingerprint": "fp1"}}), encoding="utf-8"
        )
        sp_leg.write_text(json.dumps({"rows": [{"tag": "legacy_tag", "n": 10}]}), encoding="utf-8")
        try:
            merge_summary_rows(
                sp_leg, [{"tag": "full_tag", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "data_fingerprint": "fp1", "n": 10}]
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Expected merge_summary_rows to resolve legacy row model_id from sibling file and reject mismatch")

    # Qwen4 CLI, data fingerprint, locking, and checkpoint compatibility.
    parser = _build_arg_parser()
    parsed_direct = parser.parse_args([
        "--mode", "eval", "--model-id", "Qwen/Qwen4-35B-A3B-FP8", "--data-dir", "./data",
        "--output-dir", "./outputs/qwen4_direct", "--datasets", "chartqa", "docvqa", "vqav2_pairs",
        "--methods", "full", "divprune", "topk", "dpp_minmax", "dpp_midrank", "mmr_minmax_a50", "mmr_midrank_a50",
        "--keep-ratios", "0.25", "0.125", "--use-cuda-graph",
    ])
    assert parsed_direct.mode == "eval" and parsed_direct.max_new_tokens == 24
    assert _build_qwen4_eval_tag("dpp_midrank", 0.125, subset="human") != _build_qwen4_eval_tag("dpp_midrank", 0.125)
    assert records_digest([{"id": "q1", "question": "A?", "answers": ["1"]}]) != records_digest(
        [{"id": "q1", "question": "A?", "answers": ["2"]}]
    )

    hw_4090 = {"device_type": "cuda", "gpu_name": "NVIDIA GeForce RTX 4090", "gpu_arch_sm": "sm_89", "cuda_version": "12.4", "torch_version": "2.8.0", "transformers_version": "5.27.0", "dtype": "auto", "attn_impl": "sdpa"}
    hw_3090 = {**hw_4090, "gpu_name": "NVIDIA GeForce RTX 3090", "gpu_arch_sm": "sm_86"}
    with tempfile.TemporaryDirectory() as td_q4:
        ckpt = Path(td_q4) / "chartqa__full.jsonl"
        recs_all = [{"id": "q1"}, {"id": "q2"}, {"id": "q3"}]
        cfg_4090 = {
            "config": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "dataset": "chartqa", "method": "full", "keep_ratio": 1.0, "subset": None, "max_new_tokens": 24, "min_pixels": 200704, "max_pixels": 1003520, "data_digest": "dg_all"},
            "hardware": hw_4090,
        }
        assert _open_and_resume_qwen4_jsonl(ckpt, dict(cfg_4090), recs_all) == []
        with ckpt.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "q1", "pred": "10", "score": 1.0}) + "\n")

        # Concurrent writer lock MUST fail fast
        with _checkpoint_lock(ckpt):
            try:
                with _checkpoint_lock(ckpt):
                    pass
            except RuntimeError:
                pass
            else:
                raise AssertionError("Expected _checkpoint_lock to block concurrent writer")

        # Changing --max-pixels or --subset on same checkpoint MUST fail fast
        cfg_px = {"config": {**cfg_4090["config"], "max_pixels": 401408}, "hardware": hw_4090}
        try:
            _open_and_resume_qwen4_jsonl(ckpt, cfg_px, recs_all)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected Qwen4 checkpoint resume to reject max_pixels mismatch")

        # Summary protocol check MUST reject mixing different model_id/limit/subset into eval_summary.json
        from scripts.eval_qwen4_moe import _update_qwen4_summary_locked

        sum_p = Path(td_q4) / "eval_summary.json"
        proto_a = {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "model_revision": None, "prune_layer": 3, "enable_thinking": False, "max_new_tokens": 24, "subset": None, "limit": 0, "min_pixels": 200704, "max_pixels": 1003520}
        _update_qwen4_summary_locked(sum_p, proto_a, hw_4090, "chartqa", "full", {"n": 2500})
        _update_qwen4_summary_locked(sum_p, proto_a, hw_4090, "docvqa", "full", {"n": 5349})
        merged_q4 = json.loads(sum_p.read_text(encoding="utf-8"))
        assert set(merged_q4["results"].keys()) == {"chartqa", "docvqa"}
        try:
            _load_or_init_qwen4_summary(sum_p, {**proto_a, "limit": 16}, hw_4090)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected _load_or_init_qwen4_summary to reject limit mismatch")

        # Simulate 4090 -> 3090 (--allow-cross-gpu) writes row 2 and crashes -> 4090 (no override) MUST fail!
        cfg_3090 = {"config": dict(cfg_4090["config"]), "hardware": hw_3090}
        resumed = _open_and_resume_qwen4_jsonl(ckpt, cfg_3090, recs_all, allow_cross_gpu=True)
        assert len(resumed) == 1 and cfg_3090.get("cross_gpu_override") is True
        with ckpt.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "q2", "pred": "20", "score": 1.0}) + "\n")
        try:
            _open_and_resume_qwen4_jsonl(ckpt, dict(cfg_4090), recs_all, allow_cross_gpu=False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected persisted cross_gpu_override in Qwen4 JSONL header to block silent return to 4090")

    # CDPruner query cap, stratified limits, and Qwen4 layer metadata.
    from scorespacing.backbones.hooks import Qwen25VLPruner, Qwen3VLPruner
    from scripts.eval_qwen4_moe import _build_qwen4_expected_cfg

    class _DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            return "w"

    q25_stub = object.__new__(Qwen25VLPruner)
    q25_stub.tokenizer = _DummyTok()
    q25_stub.suffix_token_lists = []
    q3_stub = object.__new__(Qwen3VLPruner)
    q3_stub.tokenizer = _DummyTok()
    q3_stub.suffix_token_lists = []
    long_ids = list(range(100))
    assert len(q25_stub._select_query_rows(long_ids, 10, 70, "cdpruner_l0")) == 60
    assert len(q3_stub._select_query_rows(long_ids, 10, 70, "cdpruner_l0")) == 32
    assert len(q25_stub._select_query_rows(long_ids, 10, 70, "dpp_midrank")) == 32

    with tempfile.TemporaryDirectory() as td_strat:
        cqa_dir = Path(td_strat) / "chartqa"
        cqa_dir.mkdir()
        cqa_recs = [
            {"id": f"h{i}", "subset": "human", "question": "q", "answers": ["1"], "image": "a.jpg"} for i in range(10)
        ] + [
            {"id": f"a{i}", "subset": "augmented", "question": "q", "answers": ["1"], "image": "a.jpg"} for i in range(10)
        ]
        (cqa_dir / "meta.json").write_text(json.dumps(cqa_recs), encoding="utf-8")
        strat_6, _, _ = load_records(Path(td_strat), "chartqa", limit=6)
        assert sum(r["subset"] == "human" for r in strat_6) == 3
        assert sum(r["subset"] == "augmented" for r in strat_6) == 3
        # Subset filter applied after stratified load_records matches eval_qwen4_moe.py parity
        assert len([r for r in strat_6 if r.get("subset") == "human"]) == 3

        vqa_dir = Path(td_strat) / "vqav2_pairs"
        vqa_dir.mkdir()
        vqa_recs = []
        for idx, atype in enumerate(["other"] * 4 + ["number"] * 3 + ["yes/no"] * 3):
            vqa_recs.append({"id": f"p{idx}_A", "pair_id": f"pair_{idx}", "answer_type": atype, "question": "q", "answers": ["yes"], "majority_answer": "yes", "image": f"i{idx}_a.jpg"})
            vqa_recs.append({"id": f"p{idx}_B", "pair_id": f"pair_{idx}", "answer_type": atype, "question": "q", "answers": ["no"], "majority_answer": "no", "image": f"i{idx}_b.jpg"})
        (vqa_dir / "meta.json").write_text(json.dumps(vqa_recs), encoding="utf-8")
        vqa_10, _, _ = load_records(Path(td_strat), "vqav2_pairs", limit=10)
        types = [r["answer_type"] for r in vqa_10[::2]]
        assert set(types) == {"other", "number", "yes/no"} and len(vqa_10) == 10

        # Qwen4 DivPrune records prune_layer=0 in checkpoint header while non-L0 methods record default layer
        q4_div_cfg = _build_qwen4_expected_cfg(
            model_id="Qwen/Qwen4-35B-A3B-FP8", model_revision=None, dataset="chartqa", method="divprune",
            keep_ratio=0.125, default_prune_layer=3, use_cuda_graph=False,
            max_new_tokens=24, min_pixels=200704, max_pixels=1003520, subset=None, limit=0,
            data_digest="abc", hardware=hw_4090,
        )
        q4_dpp_cfg = _build_qwen4_expected_cfg(
            model_id="Qwen/Qwen4-35B-A3B-FP8", model_revision=None, dataset="chartqa", method="dpp_midrank",
            keep_ratio=0.125, default_prune_layer=3, use_cuda_graph=False,
            max_new_tokens=24, min_pixels=200704, max_pixels=1003520, subset=None, limit=0,
            data_digest="abc", hardware=hw_4090,
        )
        assert q4_div_cfg["config"]["prune_layer"] == 0
        assert q4_dpp_cfg["config"]["prune_layer"] == 3
        div_ckpt = Path(td_strat) / "chartqa__divprune_r0125.jsonl"
        _open_and_resume_qwen4_jsonl(div_ckpt, q4_div_cfg, [{"id": "q1"}])
        div_hdr = json.loads(div_ckpt.read_text(encoding="utf-8").splitlines()[0])
        assert div_hdr["config"]["prune_layer"] == 0


def test_image_run_identity():
    import os
    from unittest.mock import patch
    from scripts.eval_image import _save_run, build_eval_output_tag, resolve_revision

    commit = "a" * 40
    with patch("huggingface_hub.hf_hub_download", return_value=f"snapshots/{commit}/config.json") as download:
        assert resolve_revision("org/model", "stable") == (commit, commit)
        download.assert_called_once_with("org/model", "config.json", revision="stable")

    def tag(ratio=.25, alpha=.5, trace=False):
        return build_eval_output_tag("qwen25_vl", "chartqa", "mmr_custom", ratio, 2,
                                     eff_cal="midrank", eff_alpha=alpha, trace_selection=trace)

    assert len({tag(), tag(alpha=.50000001), tag(ratio=.25000001), tag(trace=True)}) == 4
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        weights = folder / "model.safetensors"
        weights.write_bytes(b"abc")
        (folder / "model.bin").write_bytes(b"xyz")
        with patch.object(Path, "open", side_effect=AssertionError("Read checkpoint weights")):
            rev = resolve_revision(td, None)
        assert rev == resolve_revision(td, None)
        stat = weights.stat()
        os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        assert rev[0] is None and rev != resolve_revision(td, None)
        template = folder / "chat_template.jinja"
        template.write_bytes(b"abc")
        rev = resolve_revision(td, None)
        template.write_bytes(b"abd")
        assert rev != resolve_revision(td, None)
        sp = folder / "summary.json"
        pred = folder / "a.json"
        row = dict(tag="a", model_id="org/model", model_revision=commit, data_fingerprint="data",
                   data_digest="inputs", config_sha256="cfg")
        cfg = dict(model_revision=commit, hardware=None, trace_selection=False)
        _save_run(sp, {"config": cfg, "predictions": [1]}, row, False)
        original = (sp.read_bytes(), pred.read_bytes())
        for new_cfg, new_row in [
            (dict(cfg, trace_selection=True), row),
            (cfg, dict(row, config_sha256="other")),
            (dict(cfg, model_revision="b"), dict(row, model_revision="b", tag="b")),
        ]:
            try:
                _save_run(sp, {"config": new_cfg}, new_row, False)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted incompatible run")
            assert original == (sp.read_bytes(), pred.read_bytes())
            assert not (folder / "b.json").exists()


def test_qwen4_full_resets_last_stats():
    """Verify Qwen4MoEPruner resets last_stats on every prefill so method='full' never inherits stale pruned stats."""
    import sys
    from types import ModuleType, SimpleNamespace
    from scorespacing.backbones.qwen4_moe import Qwen4MoePruner

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Identity()

        def forward(self, hidden_states, **kwargs):
            return (hidden_states,)

    class _DummyLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
                hidden_size=8,
            )
            self.layers = nn.ModuleList([_DummyLayer() for _ in range(4)])

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            h = inputs_embeds
            for layer in self.layers:
                h = layer(h)[0]
            return h

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(image_token_id=99)
            self.model = SimpleNamespace(language_model=_DummyLLM())

    class _DummyTok:
        def encode(self, s, add_special_tokens=False):
            return [1, 2]

        def convert_tokens_to_ids(self, tok):
            return None

    stub_keys = (
        "transformers.models.qwen4_moe",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
    )
    saved = {k: sys.modules.get(k) for k in stub_keys}
    pruner = None
    try:
        if "transformers.models.qwen4_moe.modeling_qwen4_moe" not in sys.modules:
            pkg = ModuleType("transformers.models.qwen4_moe")
            mod = ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
            mod.create_compression_mask = lambda *a, **kw: None
            sys.modules["transformers.models.qwen4_moe"] = pkg
            sys.modules["transformers.models.qwen4_moe.modeling_qwen4_moe"] = mod
        model = _DummyModel()
        pruner = Qwen4MoePruner(model, _DummyTok(), prune_layer=3)
        # Simulate stale pruned stats from a prior run
        pruner.last_stats = {"n_vis_orig": 260, "n_vis_kept": 32, "orig_seq_len": 300, "dpp_fallbacks": 1, "prune_ms": 2.602}
        pruner.configure(method="full", keep_ratio=1.0)
        pruner.active_layout = ([1, 2, 3, 4, 5], [6, 7])
        # Prefill step (seq_len=10 > 1) must overwrite last_stats cleanly with actual visual length and prune_ms=0.0
        model.model.language_model(inputs_embeds=torch.zeros(1, 10, 8))
        assert pruner.last_stats == {
            "n_vis_orig": 5,
            "n_vis_kept": 5,
            "orig_seq_len": 10,
            "dpp_fallbacks": 0,
            "prune_ms": 0.0,
        }, pruner.last_stats
        # Decode step (seq_len=1) must preserve the prefill stats
        model.model.language_model(inputs_embeds=torch.zeros(1, 1, 8))
        assert pruner.last_stats["n_vis_orig"] == 5 and pruner.last_stats["prune_ms"] == 0.0
    finally:
        if pruner is not None:
            pruner.remove_hooks()
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_scope_and_fastv_dispatch():
    from scorespacing.backbones.common import FASTV_METHODS, SCOPE_METHODS
    from scorespacing.selectors import select_scope

    torch.manual_seed(7)
    n, d, k = 64, 16, 8
    feats = torch.randn(n, d)
    scores = torch.exp(torch.randn(n) * 2.0)

    # SCOPE selector: minmax / midrank + edge cases + invalid alpha/NaN rejection
    for cal in ("minmax", "midrank"):
        sel = select_scope(feats, scores, k, alpha=1.0, calibration=cal)
        assert sel.shape == (k,) and torch.equal(sel, sel.unique(sorted=True))
    assert select_scope(feats, scores, 0).numel() == 0
    assert torch.equal(select_scope(feats, scores, n), torch.arange(n))
    for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
        try:
            select_scope(feats, scores, k, alpha=bad_alpha)
            raise AssertionError(f"Expected ValueError for alpha={bad_alpha}")
        except ValueError:
            pass

    assert "fastv_last" in FASTV_METHODS
    for m in sorted(FASTV_METHODS):
        cfg = PrunerConfig(method=m, keep_ratio=0.125, prune_layer=2)
        cfg.validate(num_layers=28)
        sel, fb, tel = dispatch_visual_selection(
            cfg,
            visual_hidden=feats,
            input_visual_embeds=feats,
            query_embeds=feats[:4],
            query_scores=None,
            fastv_scores=scores,
            dart_normed=None,
            dart_key_states=None,
            vis_cols=None,
            text_start=None,
            k=k,
        )
        assert sel.shape == (k,) and int(fb) == 0
        assert not tel and torch.equal(sel, select_topk(scores, k))

    assert {"scope_minmax", "scope_midrank"}.issubset(SCOPE_METHODS)
    for m in sorted(SCOPE_METHODS):
        cfg = PrunerConfig(
            method=m,
            keep_ratio=0.125,
            prune_layer=2,
        )
        cfg.validate(num_layers=28)
        sel, fb, tel = dispatch_visual_selection(
            cfg,
            visual_hidden=feats,
            input_visual_embeds=feats,
            query_embeds=feats[:4],
            query_scores=scores,
            fastv_scores=None,
            dart_normed=None,
            dart_key_states=None,
            vis_cols=None,
            text_start=None,
            k=k,
        )
        assert sel.shape == (k,) and int(fb) == 0
        assert not tel
        assert torch.equal(sel, select_scope(feats, scores, k, calibration=cfg.effective_calibration()))

    from scorespacing.backbones.hooks import _BasePruner
    from scorespacing.data import PROMPT_SUFFIX

    class _MiniTok:
        def __init__(self):
            self._v: dict[str, int] = {}
            self._inv: dict[int, str] = {}
            self.all_special_ids: list[int] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out = []
            for tok in text.replace("\n", " \n ").split(" "):
                if tok == "":
                    continue
                if tok not in self._v:
                    tid = len(self._v) + 10
                    self._v[tok] = tid
                    self._inv[tid] = tok
                out.append(self._v[tok])
            return out

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return " ".join(self._inv.get(int(i), "") for i in ids)

    mini_tok = _MiniTok()
    bp = _BasePruner(torch.nn.Linear(2, 2), mini_tok, num_layers=6)
    q_ids = mini_tok.encode("What is the value?\n" + PROMPT_SUFFIX["chartqa"])
    full_ids = [1, 2, 3] + q_ids
    bp.configure("dpp_midrank", 0.125, prune_layer=2)
    clean_rows = bp._select_query_rows(full_ids, 3, len(full_ids), "dpp_midrank")
    assert clean_rows == list(range(3, 3 + len(mini_tok.encode("What is the value?"))))


if __name__ == "__main__":
    test_power_law()
    test_parameterized_calibrations_and_edge_cases()
    test_four_token_example()
    test_selectors_and_cuda_graph_eager_fallback_parity()
    test_mmr_full_selection_order()
    test_config_validation_and_pair_safe_limit()
    test_metrics_upstream_sanity()
    test_hardware_provenance_and_cross_gpu_guards()
    test_qwen4_moe_helpers()
    test_qwen4_full_resets_last_stats()
    test_image_run_identity()
    test_prepare_data_and_script_helpers()
    test_scope_and_fastv_dispatch()
    print("ALL_SCORESPACING_TESTS_PASSED")
