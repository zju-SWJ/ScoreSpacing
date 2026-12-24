"""CPU checks for the Qwen2.5-VL FastV and HAWK score-source comparisons."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from scorespacing.backbones import hooks
from scorespacing.backbones.common import SOURCE_METHODS, PrunerConfig
from scorespacing.selectors import _source_minmax, select_dpp, select_mmr
from scripts import eval_image


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(12)
        self.self_attn = nn.Module()
        self.self_attn.head_dim = 6
        self.self_attn.num_key_value_heads = 4
        self.self_attn.num_key_value_groups = 7
        self.self_attn.q_proj = nn.Linear(12, 28 * 6)
        self.self_attn.k_proj = nn.Linear(12, 4 * 6)

    def forward(self, hidden, **kwargs):
        self.seen = kwargs["position_ids"][0, 0].tolist()
        return (hidden + self.input_layernorm(hidden) * 0.25,)


def _fixture():
    torch.manual_seed(43)
    model = nn.Module()
    model.config = SimpleNamespace(rope_scaling={"mrope_section": [1, 1, 1]})
    llm = model.model = nn.Module()
    llm.layers = nn.ModuleList([_Layer() for _ in range(3)])
    llm.norm = nn.Identity()
    theta = torch.randn(3, 1, 66, 6)
    llm.rotary_emb = lambda hidden, position_ids: (theta.cos(), theta.sin())
    tokenizer = SimpleNamespace(encode=lambda *a, **kw: [88, 99], decode=lambda *a, **kw: "word")
    return model, tokenizer, torch.randn(1, 66, 12)


def _reference(layer, hidden, vis, rows, rope=None):
    """Explicitly expand all heads and score the full sequence before slicing."""
    x = layer.input_layernorm(hidden)
    q = layer.self_attn.q_proj(x).reshape(66, 28, 6).transpose(0, 1)
    k = layer.self_attn.k_proj(x).reshape(66, 4, 6).transpose(0, 1).repeat_interleave(7, 0)
    if rope is not None:
        cos, sin = (torch.stack([t[i % 3, 0, :, i] for i in range(6)], -1) for t in rope)
        def rotate(x):
            return x * cos + torch.cat((-x[..., 3:], x[..., :3]), -1) * sin
        scores = (rotate(q) @ rotate(k).transpose(-1, -2)) / 6**0.5
        return scores[:, -1].softmax(-1)[:, vis].mean(0)
    scores = ((q @ k.transpose(-1, -2)) / 6**0.5)[:, rows][:, :, vis].mean(1)
    weights = scores.new_tensor(hooks._HAWK_WEIGHTS)
    return weights @ nn.functional.normalize(scores, dim=-1)


@torch.no_grad()
def test_scores_and_layers():
    model, tokenizer, x = _fixture()
    llm = model.model
    pruner = hooks.Qwen25VLPruner(model, tokenizer)
    pruner.save_indices = True
    vis, rows = list(range(1, 17)), list(range(18, 64))
    ids = [0] * 62 + [88, 99, 100, 101]
    pos = torch.arange(66).view(1, 1, -1).expand(3, 1, -1)
    first = llm.layers[0](x, position_ids=pos)[0]
    second = llm.layers[1](first, position_ids=pos)[0]
    for source, cut, features, scores in (
        ("hawk", 0, x[0, vis], _reference(llm.layers[0], x, vis, rows)),
        ("fastv", 2, second[0, vis], _reference(llm.layers[1], first, vis, rows, llm.rotary_emb(x, pos))),
    ):
        for method in SOURCE_METHODS:
            pruner.configure(method, .125, score_source=source)
            assert pruner.cfg.prune_layer == cut
            query = pruner._select_query_rows(ids, 18, 64, method)
            assert query == rows if source == "hawk" else len(query) == 32
            pruner.active_layout = (vis, query)
            with patch.object(hooks, "dispatch_visual_selection", wraps=hooks.dispatch_visual_selection) as select:
                llm(inputs_embeds=x, position_ids=pos)
                inputs = select.call_args.kwargs
                torch.testing.assert_close(inputs["visual_hidden"], features)
                torch.testing.assert_close(inputs["query_scores"], scores, atol=1e-6, rtol=1e-5)
            mapping = "minmax" if "minmax" in method else "midrank"
            selected = (select_dpp(features, scores, 2, calibration=mapping)[0] if method.startswith("dpp")
                        else select_mmr(features, scores, 2, calibration=mapping))
            assert torch.equal(pruner.last_stats["selected"], selected)
            keep = sorted([0, *[vis[i] for i in selected.tolist()], *range(17, 66)])
            assert [layer.seen for layer in llm.layers] == [list(range(66))] * cut + [keep] * (3 - cut)

    assert hooks._HAWK_WEIGHTS[26] == 0 and abs(sum(hooks._HAWK_WEIGHTS) - 1) < 1e-6
    zero = hooks._qwen25_hawk_scores(llm.layers[0], x * float("nan"), rows, torch.tensor(vis))
    assert torch.equal(zero, torch.zeros_like(zero))


def test_edge_cases():
    x = torch.tensor([0., 1e-10])
    torch.testing.assert_close(_source_minmax(x), torch.tensor([0., .01]))
    torch.testing.assert_close(_source_minmax(x, dpp_eps=1e-6), torch.tensor([1e-6, 1.]))
    assert _source_minmax(x * 0, dpp_eps=1e-6).tolist() == [.5, .5]
    for source, method, layer in (("hawk", "dpp_midrank", 2), ("fastv", "mmr_minmax_a50", 0),
                                  ("hawk", "topk", 0), ("unknown", "dpp_midrank", 2)):
        try:
            PrunerConfig(method=method, score_source=source, prune_layer=layer).validate()
        except ValueError:
            continue
        raise AssertionError("Incompatible source configuration accepted")


def test_cli():
    with TemporaryDirectory() as folder:
        argv = ["eval_image.py", "--backbone", "qwen25_vl", "--dataset", "chartqa", "--data-dir", folder,
                "--output-dir", folder, "--keep-ratios", "0.125", "--score-source"]
        with patch.object(eval_image, "load_records") as load:
            for flags in (["hawk", "--paper-query-span"], ["fastv", "--methods", "full"],
                          ["hawk", "--prune-layer", "2"], ["fastv", "--backbone", "llava_next"]):
                with patch.object(sys, "argv", argv + flags), redirect_stderr(StringIO()):
                    try:
                        eval_image.main()
                    except SystemExit as exc:
                        assert exc.code == 2
                    else:
                        raise AssertionError("Invalid source flags accepted")
            load.assert_not_called()

        for source in ("fastv", "hawk"):
            model, tokenizer, _ = _fixture()
            with (patch.object(sys, "argv", argv + [source]),
                  patch.object(eval_image, "resolve_revision", return_value=(None, "test")),
                  patch.object(eval_image, "load_records", return_value=([dict(id=1, answers=["yes"])], {}, "fp")),
                  patch.object(eval_image, "load_backbone", return_value=(model, None, tokenizer, {})),
                  patch.object(eval_image, "collect_hardware_provenance", return_value={"device_type": "cpu"}),
                  patch.object(eval_image, "predict_one", return_value=("yes", dict(n_vis_orig=16, n_vis_kept=2))),
                  redirect_stdout(StringIO())):
                eval_image.main()
            configs = [json.loads(p.read_text(encoding="utf-8"))["config"]
                       for p in Path(folder).glob(f"*_source-{source}_*.json")]
            assert len(configs) == 4 and {c["method"] for c in configs} == set(SOURCE_METHODS)
            assert all(c["score_source"] == source and not c["paper_query_span"] for c in configs)
            assert all(c["prune_layer"] == (0 if source == "hawk" else 2) for c in configs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_scores_and_layers()
    test_edge_cases()
    test_cli()
    print("Score source checks passed")
