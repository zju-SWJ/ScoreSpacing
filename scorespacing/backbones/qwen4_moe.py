"""ScoreSpacing visual token pruning adapter for Qwen4-MoE hybrid VLMs.

Supports HuggingFace transformers>=5.26 Qwen4-MoE architectures interleaving
Gated DeltaNet linear attention layers with sparse Qwen Sparse Attention (QSA /
`indexed_attention`) layers, Hyper-Connections, and Per-Layer Embeddings (PLE),
using direct answers.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F

from scorespacing.data import PROMPT_SUFFIX, extract_query_rows
from scorespacing.selectors import (
    CUDAGraphDPPSolver,
    select_agilepruner,
    select_divprune,
    select_dpp,
    select_mmr,
    select_topk,
)

DEFAULT_QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_MIN_PIXELS = 256 * 28 * 28
DEFAULT_MAX_PIXELS = 1280 * 28 * 28
FULL_ATTN_TYPES = frozenset({"full_attention", "indexed_attention"})
QWEN4_L0_METHODS = frozenset({"divprune"})
QWEN4_CORE_METHODS = (
    "full",
    "divprune",
    "topk",
    "dpp_minmax",
    "dpp_midrank",
    "mmr_minmax_a50",
    "mmr_midrank_a50",
)
QWEN4_SUPPORTED_METHODS = QWEN4_CORE_METHODS + ("agilepruner",)

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>\s*", re.S)
_THINK_ORPHAN_CLOSE_RE = re.compile(r"^.*?</think>\s*", re.S)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.S)


def locate_text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Locate the decoder module exposing `.layers` across multimodal wrapper layouts."""
    candidates = (
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
    )
    for mod in candidates:
        if mod is not None and hasattr(mod, "layers") and len(mod.layers) > 0:
            return mod
    attrs = [k for k in dir(model) if not k.startswith("_")]
    raise RuntimeError(
        f"Unable to locate text backbone with `.layers` on {type(model).__name__}; attrs={attrs[:30]}"
    )


def get_layer_types(llm: torch.nn.Module) -> list[str]:
    """Return per-layer attention type tags (`linear_attention`, `indexed_attention`, etc.)."""
    cfg = getattr(llm, "config", None)
    lt = getattr(cfg, "layer_types", None)
    if lt is not None and len(lt) == len(llm.layers):
        return list(lt)
    out: list[str] = []
    for layer in llm.layers:
        if hasattr(layer, "self_attn"):
            out.append("indexed_attention")
        elif hasattr(layer, "linear_attn"):
            out.append("linear_attention")
        else:
            out.append("unknown")
    return out


def detect_first_full_attn_layer(llm: torch.nn.Module) -> int:
    """Return the 0-indexed first sparse/full attention (`self_attn`) decoder layer."""
    layer_types = get_layer_types(llm)
    for idx, (lt, layer) in enumerate(zip(layer_types, llm.layers)):
        if lt in FULL_ATTN_TYPES and hasattr(layer, "self_attn"):
            return idx
    raise RuntimeError(f"No indexed/full attention layer with `self_attn` found in layer_types={layer_types}")


def resolve_image_token_ids(model: torch.nn.Module, processor: Any) -> set[int]:
    """Resolve image placeholder token IDs from model config and tokenizer."""
    ids: set[int] = set()
    cfg = getattr(model, "config", None)
    for attr in ("image_token_id", "vision_token_id"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    tok = getattr(processor, "tokenizer", processor)
    for token_str in ("<|image_pad|>", "<|vision_pad|>", "<image>"):
        tid = tok.convert_tokens_to_ids(token_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            ids.add(tid)
    if not ids:
        raise RuntimeError("Could not resolve image placeholder token id from model.config or tokenizer.")
    return ids


def resolve_vision_delimiter_ids(model: torch.nn.Module, processor: Any) -> set[int]:
    """Resolve vision boundary and special token IDs excluded from clean query spans."""
    ids: set[int] = set()
    tok = getattr(processor, "tokenizer", processor)
    if hasattr(tok, "all_special_ids"):
        ids.update(int(i) for i in tok.all_special_ids if isinstance(i, int) and i >= 0)
    cfg = getattr(model, "config", None)
    for attr in ("vision_start_token_id", "vision_end_token_id", "image_token_id", "video_token_id"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    for s in ("<|vision_end|>", "<|vision_start|>", "<|image_end|>", "<|image_start|>", "<|vision_pad|>", "<|image_pad|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            ids.add(tid)
    return ids


def _pre_attn_single_stream(layer: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Fold multi-stream hyper-connection state into the exact single-stream input entering `self_attn`."""
    if getattr(layer, "ple", None) is not None:
        raise RuntimeError(
            f"Layer {type(layer).__name__} has an active PLE submodule; choose a non-PLE indexed_attention layer."
        )
    if hasattr(layer, "attn_hyper_connection") and layer.attn_hyper_connection is not None:
        normed_h, _, _ = layer.attn_hyper_connection(hidden)
        return normed_h
    if hasattr(layer, "input_layernorm") and layer.input_layernorm is not None:
        return layer.input_layernorm(hidden)
    raise RuntimeError(f"Layer {type(layer).__name__} lacks both `attn_hyper_connection` and `input_layernorm`.")


def _extract_qwen4_attn_rows(
    layer: torch.nn.Module,
    normed_h: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    rows: list[int],
    vis_cols: torch.Tensor,
    cfg: Any,
) -> torch.Tensor:
    """Compute exact Qwen4-MoE QSA query-to-vision causal softmax rows in FP32."""
    from transformers.masking_utils import build_selection_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb as qwen4_apply_rope

    if not hasattr(layer, "self_attn"):
        raise RuntimeError(f"Layer {type(layer).__name__} has no `self_attn`.")
    attn = layer.self_attn
    seq_len = normed_h.shape[1]
    device = normed_h.device
    head_dim = int(getattr(attn, "head_dim", getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)))
    num_heads = int(getattr(attn, "num_heads", getattr(cfg, "num_attention_heads", 0)))
    num_kv_heads = int(getattr(attn, "num_key_value_heads", getattr(cfg, "num_key_value_heads", num_heads)))
    cos, sin = position_embeddings

    k_raw = attn.k_proj(normed_h)
    kv_heads = k_raw.shape[-1] // head_dim
    if num_kv_heads and kv_heads != num_kv_heads:
        raise RuntimeError(f"Unexpected k_proj width {k_raw.shape[-1]} vs num_kv_heads={num_kv_heads} * d={head_dim}")
    k = k_raw.view(1, seq_len, kv_heads, head_dim)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)
    k = k.transpose(1, 2)
    _, k = qwen4_apply_rope(k, k, cos, sin)
    kt = k[0].float().transpose(1, 2)

    qsa_sel_mask: torch.Tensor | None = None
    if hasattr(attn, "indexer") and attn.indexer is not None:
        budget = int(getattr(attn.indexer, "token_budget", seq_len))
        if seq_len > budget and attention_mask is not None:
            topk_indices = attn.indexer(
                hidden_states=normed_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
            )
            qsa_sel_mask = build_selection_mask(topk_indices, seq_len)
            if qsa_sel_mask.ndim == 4:
                qsa_sel_mask = qsa_sel_mask[:, 0]

    scale = float(getattr(attn, "scaling", 1.0 / math.sqrt(head_dim)))
    key_positions = torch.arange(seq_len, device=device)
    result: list[torch.Tensor] = []

    for chunk in range(0, len(rows), 32):
        r = torch.tensor(rows[chunk : chunk + 32], device=device, dtype=torch.long)
        chosen = normed_h.index_select(1, r)
        q_raw = attn.q_proj(chosen)
        q_dim = q_raw.shape[-1]
        if num_heads and q_dim == 2 * num_heads * head_dim:
            q, _gate = torch.chunk(q_raw.view(1, r.numel(), num_heads, head_dim * 2), 2, dim=-1)
            q_heads = num_heads
        elif num_heads and q_dim == num_heads * head_dim:
            q = q_raw.view(1, r.numel(), num_heads, head_dim)
            q_heads = num_heads
        else:
            raise RuntimeError(
                f"Unexpected q_proj output dim {q_dim} (num_heads={num_heads}, head_dim={head_dim})."
            )
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q.contiguous())
        q = q.transpose(1, 2)
        cos_r = cos.index_select(-2, r)
        sin_r = sin.index_select(-2, r)
        q, _ = qwen4_apply_rope(q, q, cos_r, sin_r)
        groups = q_heads // kv_heads
        q_f = q[0].float().reshape(kv_heads, groups * r.numel(), head_dim)
        logits = (q_f @ kt).view(kv_heads, groups, r.numel(), seq_len) * scale
        logits.masked_fill_(key_positions > r[:, None], -torch.inf)
        if qsa_sel_mask is not None:
            row_allow = qsa_sel_mask[0].index_select(0, r)
            logits.masked_fill_(~row_allow[None, None, :, :], -torch.inf)
        result.append(logits.softmax(dim=-1).index_select(-1, vis_cols).mean((0, 1)))
    return torch.cat(result, dim=0)


def slice_seq_dim(obj: Any, keep: torch.Tensor, orig_len: int) -> Any:
    """Slice sequence-length axes of decoder layer kwargs to match pruned visual indices."""
    if obj is None:
        return None
    if isinstance(obj, tuple):
        return tuple(slice_seq_dim(v, keep, orig_len) for v in obj)
    if isinstance(obj, list):
        return [slice_seq_dim(v, keep, orig_len) for v in obj]
    if not isinstance(obj, torch.Tensor):
        return obj
    idx = keep if keep.device == obj.device else keep.to(obj.device)
    if obj.ndim == 1 and obj.shape[0] == orig_len:
        return obj.index_select(0, idx)
    if obj.ndim == 2:
        if obj.shape[1] == orig_len:
            return obj.index_select(1, idx)
        if obj.shape[0] == orig_len:
            return obj.index_select(0, idx)
    if obj.ndim == 3:
        if obj.shape[1] == orig_len:
            return obj.index_select(1, idx)
        if obj.shape[2] == orig_len:
            return obj.index_select(2, idx)
    return obj


class Qwen4MoePruner:
    """Zero-rewrite per-layer pre-hook visual token pruner for Qwen4-MoE hybrid VLMs."""

    def __init__(
        self,
        model: torch.nn.Module,
        processor: Any,
        *,
        prune_layer: int | None = None,
        use_dpp_graph: bool = False,
    ):
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.llm = locate_text_backbone(model)
        self.layer_types = get_layer_types(self.llm)
        self.hidden_size = int(getattr(self.llm.config, "hidden_size"))
        self.default_prune_layer = (
            detect_first_full_attn_layer(self.llm) if prune_layer is None else int(prune_layer)
        )
        if (
            self.default_prune_layer < 0
            or self.default_prune_layer >= len(self.llm.layers)
            or self.layer_types[self.default_prune_layer] not in FULL_ATTN_TYPES
            or not hasattr(self.llm.layers[self.default_prune_layer], "self_attn")
        ):
            raise ValueError(
                f"prune_layer={self.default_prune_layer} is not a valid indexed/full attention layer. "
                f"layer_types={self.layer_types}"
            )
        self.image_token_ids = resolve_image_token_ids(model, processor)
        self.delimiter_ids = resolve_vision_delimiter_ids(model, processor)
        self.suffix_token_lists = [
            self.tokenizer.encode(s, add_special_tokens=False) for s in PROMPT_SUFFIX.values()
        ] + [
            self.tokenizer.encode("\n" + s, add_special_tokens=False) for s in PROMPT_SUFFIX.values()
        ]

        self.method = "full"
        self.keep_ratio = 1.0
        self.prune_layer = self.default_prune_layer
        self.use_dpp_graph = bool(use_dpp_graph)
        self._dpp_solver = CUDAGraphDPPSolver()
        self.active_layout: tuple[list[int], list[int]] | None = None
        self.save_indices = False
        self.last_stats: dict[str, Any] = {}
        self._pass_state: dict[str, Any] = {}
        self._last_pruned_cut_layer: int | None = None
        self._handles: list[Any] = []
        self._install_hooks()

    def configure(self, method: str, keep_ratio: float, *, use_dpp_graph: bool | None = None) -> None:
        if method not in QWEN4_SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method {method!r}. Expected one of {QWEN4_SUPPORTED_METHODS}")
        self.method = method
        self.keep_ratio = float(keep_ratio)
        self.prune_layer = 0 if method in QWEN4_L0_METHODS else self.default_prune_layer
        if use_dpp_graph is not None:
            self.use_dpp_graph = bool(use_dpp_graph)
        self._last_pruned_cut_layer = None

    def set_layout_from_input_ids(self, input_ids: torch.Tensor) -> tuple[list[int], list[int]]:
        ids = input_ids[0].tolist()
        vis_cols = [i for i, tid in enumerate(ids) if tid in self.image_token_ids]
        if not vis_cols:
            raise RuntimeError("No visual tokens found in input_ids; verify image_token_ids.")
        vis_end = vis_cols[-1] + 1
        stop = len(ids)
        for marker in ("<|im_end|>", "<|turn|>", "<|assistant|>"):
            mid = self.tokenizer.convert_tokens_to_ids(marker)
            if isinstance(mid, int) and mid >= 0:
                try:
                    pos = ids.index(mid, vis_end)
                    stop = min(stop, pos)
                except ValueError:
                    pass
        while vis_end < stop and ids[vis_end] in self.delimiter_ids:
            vis_end += 1
        query_rows = extract_query_rows(ids, vis_end, stop, self.tokenizer, self.suffix_token_lists, max_rows=32)
        self.active_layout = (vis_cols, query_rows)
        return vis_cols, query_rows

    def _choose_local(
        self,
        layer: torch.nn.Module,
        hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attention_mask: torch.Tensor | None,
        vis_cols: torch.Tensor,
        query_rows: list[int],
        k: int,
    ) -> tuple[torch.Tensor, int]:
        fallbacks = 0
        solver = self._dpp_solver if self.use_dpp_graph else None
        if self.method == "divprune":
            raw_vis = hidden[0, :, : self.hidden_size].index_select(0, vis_cols)
            local = select_divprune(raw_vis, k)
        else:
            normed_h = _pre_attn_single_stream(layer, hidden)
            visual = normed_h[0].index_select(0, vis_cols)
            if position_embeddings is None:
                raise RuntimeError("position_embeddings missing at prune_layer.")
            scores = _extract_qwen4_attn_rows(
                layer, normed_h, position_embeddings, attention_mask, query_rows, vis_cols, self.llm.config
            ).mean(0)
            if self.method == "topk":
                local = select_topk(scores, k)
                if self.keep_ratio == 0.125:
                    self.last_stats["attention"] = scores.detach()
            elif self.method == "dpp_minmax":
                local, fallbacks = select_dpp(visual, scores, k, calibration="minmax", solver=solver)
            elif self.method == "dpp_midrank":
                local, fallbacks = select_dpp(visual, scores, k, calibration="midrank", solver=solver)
            elif self.method == "mmr_minmax_a50":
                local = select_mmr(visual, scores, k, alpha=0.50, calibration="minmax")
            elif self.method == "mmr_midrank_a50":
                local = select_mmr(visual, scores, k, alpha=0.50, calibration="midrank")
            elif self.method == "agilepruner":
                local = select_agilepruner(visual, scores, k)
            else:
                raise ValueError(f"Unsupported method: {self.method}")
        return local.sort().values, int(fallbacks)

    def _install_hooks(self) -> None:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask

        def _llm_pre(_module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
            inputs_embeds = kwargs.get("inputs_embeds")
            input_ids = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else (args[0] if args else None)
            seq_len = (
                inputs_embeds.shape[1]
                if isinstance(inputs_embeds, torch.Tensor)
                else (input_ids.shape[1] if isinstance(input_ids, torch.Tensor) else 0)
            )
            if seq_len > 1:
                self._last_pruned_cut_layer = None
                n_vis = len(self.active_layout[0]) if self.active_layout is not None else 0
                self.last_stats = {
                    "n_vis_orig": int(n_vis),
                    "n_vis_kept": int(n_vis),
                    "orig_seq_len": int(seq_len),
                    "dpp_fallbacks": 0,
                    "prune_ms": 0.0,
                }
            self._pass_state = {
                "keep": None,
                "orig_len": None,
                "removed": 0,
                "layout": self.active_layout,
            }
            self.active_layout = None

        self._handles.append(self.llm.register_forward_pre_hook(_llm_pre, with_kwargs=True))

        for layer_idx, decoder_layer in enumerate(self.llm.layers):
            is_indexed_layer = self.layer_types[layer_idx] in FULL_ATTN_TYPES

            def _make_layer_pre(idx: int, is_indexed: bool):
                def _layer_pre(module: torch.nn.Module, args: tuple, kwargs: dict):
                    hidden = args[0] if args else kwargs.get("hidden_states")
                    if hidden is None:
                        return None
                    q_len = hidden.shape[1]

                    if self.method == "full":
                        return None

                    if q_len == 1:
                        if self._last_pruned_cut_layer is not None and is_indexed:
                            cache = kwargs.get("cache")
                            if cache is None:
                                cache = kwargs.get("past_key_values")
                            if cache is not None:
                                new_kwargs = dict(kwargs)
                                new_kwargs["attention_mask"] = create_compression_mask(
                                    self.llm.config,
                                    inputs_embeds=hidden,
                                    attention_mask=None,
                                    cache=cache,
                                    layer_idx=idx,
                                )
                                return args, new_kwargs
                        return None

                    layout = self._pass_state.get("layout")
                    if layout is None:
                        return None

                    if idx == self.prune_layer:
                        if hidden.shape[0] != 1:
                            raise ValueError("Pruned forward requires batch_size == 1.")
                        conv_mask = kwargs.get("conv_mask")
                        if conv_mask is not None and not bool(conv_mask.bool().all()):
                            raise ValueError("Pruned forward does not support padded sequences.")
                        vis_cols_list, query_rows = layout
                        vis_cols = torch.tensor(vis_cols_list, device=hidden.device, dtype=torch.long)
                        n_vis = vis_cols.numel()
                        k = max(1, min(n_vis, round(n_vis * self.keep_ratio)))
                        self.last_stats.update(
                            n_vis_orig=int(n_vis),
                            n_vis_kept=int(k),
                            orig_seq_len=int(q_len),
                            dpp_fallbacks=0,
                            prune_ms=0.0,
                        )
                        if k < n_vis:
                            pos_emb = kwargs.get("position_embeddings")
                            if hidden.is_cuda:
                                torch.cuda.synchronize(hidden.device)
                            t0 = time.perf_counter()
                            local_keep, fallbacks = self._choose_local(
                                module,
                                hidden,
                                pos_emb,
                                kwargs.get("attention_mask"),
                                vis_cols,
                                query_rows,
                                k,
                            )
                            if hidden.is_cuda:
                                torch.cuda.synchronize(hidden.device)
                            self.last_stats["prune_ms"] = (time.perf_counter() - t0) * 1000.0
                            self.last_stats["dpp_fallbacks"] = fallbacks
                            if self.save_indices:
                                self.last_stats["selected"] = local_keep.detach()

                            vis_mask = torch.zeros(q_len, dtype=torch.bool, device=hidden.device)
                            vis_mask[vis_cols] = True
                            keep_mask = ~vis_mask
                            keep_mask[vis_cols.index_select(0, local_keep)] = True
                            keep = keep_mask.nonzero(as_tuple=False).squeeze(1)

                            self._pass_state["keep"] = keep
                            self._pass_state["orig_len"] = q_len
                            self._pass_state["removed"] = int(q_len - keep.numel())
                            self._last_pruned_cut_layer = self.prune_layer

                            hidden = hidden.index_select(1, keep)
                            if args:
                                args = (hidden,) + args[1:]
                            else:
                                kwargs = dict(kwargs)
                                kwargs["hidden_states"] = hidden

                    keep = self._pass_state.get("keep")
                    orig_len = self._pass_state.get("orig_len")
                    if keep is not None and orig_len is not None and idx >= self.prune_layer:
                        new_kwargs = dict(kwargs)
                        k_len = int(keep.numel())
                        if "position_embeddings" in new_kwargs and new_kwargs["position_embeddings"] is not None:
                            new_kwargs["position_embeddings"] = slice_seq_dim(
                                new_kwargs["position_embeddings"], keep, orig_len
                            )
                        if "attention_mask" in new_kwargs and new_kwargs["attention_mask"] is not None:
                            orig_mask = new_kwargs["attention_mask"]
                            if isinstance(orig_mask, torch.Tensor):
                                new_kwargs["attention_mask"] = torch.arange(
                                    0, k_len + 1, device=hidden.device, dtype=orig_mask.dtype
                                ).unsqueeze(0)
                        if "conv_mask" in new_kwargs and new_kwargs["conv_mask"] is not None:
                            new_kwargs["conv_mask"] = slice_seq_dim(new_kwargs["conv_mask"], keep, orig_len)
                        if "ple_input_ids" in new_kwargs and new_kwargs["ple_input_ids"] is not None:
                            new_kwargs["ple_input_ids"] = slice_seq_dim(new_kwargs["ple_input_ids"], keep, orig_len)
                        if "position_ids" in new_kwargs and new_kwargs["position_ids"] is not None:
                            new_kwargs["position_ids"] = slice_seq_dim(new_kwargs["position_ids"], keep, orig_len)
                        if "cache_position" in new_kwargs and isinstance(new_kwargs["cache_position"], torch.Tensor):
                            cp = new_kwargs["cache_position"]
                            if cp.ndim == 1 and cp.shape[0] == orig_len:
                                new_kwargs["cache_position"] = torch.arange(k_len, device=cp.device, dtype=cp.dtype)
                        return args, new_kwargs
                    return None

                return _layer_pre

            self._handles.append(
                decoder_layer.register_forward_pre_hook(
                    _make_layer_pre(layer_idx, is_indexed_layer), with_kwargs=True
                )
            )

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def load_qwen4_model(
    model_id: str = DEFAULT_QWEN4_MODEL_ID,
    *,
    dtype_str: str = "auto",
    attn_impl: str = "sdpa",
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
):
    """Load a Qwen4-MoE multimodal checkpoint and processor (FP8 or BF16)."""
    import transformers
    from transformers import AutoProcessor

    for dep in ("xgrammar", "tiktoken"):
        try:
            __import__(dep)
        except ImportError as exc:
            raise RuntimeError(
                f"Missing required dependency '{dep}' for Qwen4 tokenizer/processor. "
                "Install with: pip install -r requirements-qwen4.txt"
            ) from exc

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = int(min_pixels)
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = int(max_pixels)
        size_obj = getattr(img_proc, "size", None)
        if size_obj is not None:
            if isinstance(size_obj, dict):
                if "shortest_edge" in size_obj:
                    size_obj["shortest_edge"] = int(min_pixels)
                if "longest_edge" in size_obj:
                    size_obj["longest_edge"] = int(max_pixels)
            elif hasattr(size_obj, "shortest_edge") or hasattr(size_obj, "longest_edge"):
                try:
                    img_proc.size = type(size_obj)(shortest_edge=int(min_pixels), longest_edge=int(max_pixels))
                except TypeError:
                    if hasattr(size_obj, "shortest_edge"):
                        size_obj.shortest_edge = int(min_pixels)
                    if hasattr(size_obj, "longest_edge"):
                        size_obj.longest_edge = int(max_pixels)

    model_cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(
        transformers, "AutoModelForImageTextToText", None
    )
    if model_cls is None:
        raise RuntimeError("Neither AutoModelForMultimodalLM nor AutoModelForImageTextToText found in transformers.")

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": attn_impl,
        "use_kernels": False,
    }
    if dtype_str == "bf16":
        load_kwargs["dtype"] = torch.bfloat16
    elif dtype_str == "auto":
        load_kwargs["dtype"] = "auto"

    try:
        model = model_cls.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        dt = load_kwargs.pop("dtype", "auto")
        load_kwargs["torch_dtype"] = dt
        model = model_cls.from_pretrained(model_id, **load_kwargs)

    # PyTorch 2.8 / Triton 3.4 compatibility shims for transformers>=5.27 FP8 MoE kernels
    if torch.cuda.is_available() and not hasattr(torch.cuda.get_device_properties(0), "memory_clock_rate"):
        try:
            from transformers.integrations import moe as tf_moe

            def _compat_cuda_strategy(device: torch.device) -> tuple[float, bool]:
                cap = torch.cuda.get_device_capability(device)
                return 1.5e12, cap[0] in (9, 10)

            tf_moe._DEVICE_STRATEGIES["cuda"] = _compat_cuda_strategy
        except Exception:
            pass
    try:
        import triton.runtime.autotuner as _triton_at
        import triton.runtime.jit as _triton_jit

        if not hasattr(_triton_at, "JITFunction"):
            _triton_at.JITFunction = _triton_jit.JITFunction
    except Exception:
        pass

    model.eval()
    return model, processor


def build_qwen4_inputs(
    processor: Any,
    image_path: str,
    prompt_text: str,
    device: torch.device,
) -> dict[str, Any]:
    """Prepare Qwen4 inputs for direct answers."""
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    sig = inspect.signature(processor.apply_chat_template)
    has_thinking_kw = "enable_thinking" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    try:
        native_kw: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if has_thinking_kw:
            native_kw["enable_thinking"] = False
        inputs = processor.apply_chat_template(messages, **native_kw)
    except (TypeError, NotImplementedError):
        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if has_thinking_kw:
            template_kwargs["enable_thinking"] = False
        try:
            text = processor.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            text = processor.apply_chat_template(messages, **template_kwargs)
        inputs = processor(text=[text], images=[image], return_tensors="pt")
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


def decode_qwen4_answer(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[str, bool]:
    """Extract the direct answer, stripping unexpected reasoning tags."""
    gen_slice = gen_ids[0, prompt_len:]
    raw_with_special = tokenizer.decode(gen_slice, skip_special_tokens=False)
    has_close = "</think>" in raw_with_special
    had_think = ("<think>" in raw_with_special) or has_close
    if not had_think:
        return tokenizer.decode(gen_slice, skip_special_tokens=True).strip(), False
    stripped = _THINK_CLOSED_RE.sub("", raw_with_special)
    if "</think>" in stripped:
        stripped = _THINK_ORPHAN_CLOSE_RE.sub("", stripped, count=1)
    stripped = _THINK_UNCLOSED_RE.sub("", stripped)
    for sp in getattr(tokenizer, "all_special_tokens", []):
        if sp:
            stripped = stripped.replace(sp, "")
    return stripped.strip(), True
