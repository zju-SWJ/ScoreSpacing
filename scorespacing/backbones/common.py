"""Backbone-independent attention extraction and visual token selection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from ..calibrate import canonical_calibration_name
from ..data import extract_query_rows
from ..selectors import (
    CUDAGraphDPPSolver,
    select_agilepruner,
    select_cdpruner_l0,
    select_dart,
    select_divprune,
    select_dpp,
    select_mmr,
    select_scope,
    select_topk,
)

FASTV_METHODS: frozenset[str] = frozenset({"fastv_last"})

SOURCE_METHODS = ("dpp_minmax", "dpp_midrank", "mmr_minmax_a50", "mmr_midrank_a50")
SOURCE_LAYERS = {"fastv": 2, "hawk": 0}

SCOPE_METHODS: frozenset[str] = frozenset({
    "scope_minmax",
    "scope_midrank",
})

METHOD_ALIASES: dict[str, str] = {"fastv": "fastv_last"}

METHODS: tuple[str, ...] = (
    "full",
    "fastv_last",
    "divprune",
    "dart",
    "cdpruner_l0",
    "agilepruner",
    "topk",
    *SOURCE_METHODS,
    "dpp_custom",
    "mmr_custom",
    "scope_minmax",
    "scope_midrank",
)

L0_METHODS: frozenset[str] = frozenset({"divprune", "cdpruner_l0"})


def normalize_method_name(method: str) -> str:
    """Resolve user-facing method aliases."""
    name = str(method).strip()
    return METHOD_ALIASES.get(name, name)


@dataclass
class PrunerConfig:
    method: str = "full"
    keep_ratio: float = 1.0
    prune_layer: int = 2
    calibration: str = "midrank"
    mmr_alpha: float = 0.50
    scope_tensor_index: bool = False
    trace_selection: bool = False
    paper_query_span: bool = False
    mmr_streaming: bool = False
    dpp_eps: float = 1e-6
    dpp_tau: float = 1e-10
    use_dpp_graph: bool = False
    cdpruner_pre_eps_norm: bool = False
    score_source: str = "query"

    def __post_init__(self) -> None:
        self.method = normalize_method_name(self.method)

    def effective_calibration(self) -> str | None:
        if self.method in {
            "dpp_minmax",
            "mmr_minmax_a50",
            "scope_minmax",
        }:
            return "minmax"
        if self.method in {
            "dpp_midrank",
            "mmr_midrank_a50",
            "scope_midrank",
        }:
            return "midrank"
        if self.method in {"dpp_custom", "mmr_custom"}:
            return canonical_calibration_name(self.calibration)
        if self.method == "cdpruner_l0":
            return "minmax_pre" if self.cdpruner_pre_eps_norm else "minmax"
        return None

    def effective_mmr_alpha(self) -> float | None:
        if self.method in {
            "mmr_minmax_a50",
            "mmr_midrank_a50",
        }:
            return 0.50
        if self.method == "mmr_custom":
            return self.mmr_alpha
        return None

    def validate(self, *, num_layers: int | None = None) -> None:
        self.method = normalize_method_name(self.method)
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}; expected one of {METHODS}.")
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        if self.prune_layer < 0:
            raise ValueError(f"prune_layer must be >= 0, got {self.prune_layer}.")
        if num_layers is not None and self.method != "full" and self.prune_layer >= num_layers:
            raise ValueError(
                f"prune_layer={self.prune_layer} is out of range for model with {num_layers} layers (expected < {num_layers})."
            )
        if self.score_source != "query":
            if self.score_source not in SOURCE_LAYERS or self.method not in SOURCE_METHODS:
                raise ValueError(f"Unsupported score source {self.score_source!r} for {self.method}")
            if self.prune_layer != SOURCE_LAYERS[self.score_source]:
                raise ValueError(f"Incorrect pruning layer for {self.score_source}")
            if self.paper_query_span or self.mmr_streaming or self.trace_selection:
                raise ValueError("Alternative score sources require their own prompt span and dense selection")
        if self.method in L0_METHODS and self.prune_layer != 0:
            raise ValueError(f"{self.method} is a Layer-0 method and requires prune_layer == 0, got {self.prune_layer}.")
        if self.method not in L0_METHODS and self.method != "full" and self.score_source != "hawk" and self.prune_layer < 1:
            raise ValueError(f"{self.method} requires prune_layer >= 1, got {self.prune_layer}.")
        if not (0.0 <= self.mmr_alpha <= 1.0):
            raise ValueError(f"mmr_alpha must be in [0, 1], got {self.mmr_alpha}.")
        if self.method in {"dpp_custom", "mmr_custom"}:
            canonical_calibration_name(self.calibration)


def compute_gqa_attention_rows(
    decoder_layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    query_rows: list[int],
    vis_cols: torch.Tensor,
    apply_rope_fn: Callable,
    *,
    return_dart_states: bool = False,
):
    """Exact causal GQA softmax attention from query_rows to vis_cols (Qwen2.5 / Qwen3 / Llama)."""
    attn = decoder_layer.self_attn
    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        head_dim = hidden_states.shape[-1] // attn.config.num_attention_heads
    cos, sin = position_embeddings

    normed = decoder_layer.input_layernorm(hidden_states)
    k = attn.k_proj(normed).view(1, seq_len, -1, head_dim)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)
    k = k.transpose(1, 2)  # [1, kv_heads, seq_len, head_dim]
    _, k = apply_rope_fn(k, k, cos, sin)

    kv_heads = k.shape[1]
    q_heads = attn.q_proj.out_features // head_dim
    groups = q_heads // kv_heads
    kt = k[0].float().transpose(1, 2)
    key_positions = torch.arange(seq_len, device=device)

    rows_out = []
    for offset in range(0, len(query_rows), 32):
        r = torch.tensor(query_rows[offset : offset + 32], device=device, dtype=torch.long)
        q = attn.q_proj(normed.index_select(1, r)).view(1, r.numel(), -1, head_dim)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        q = q.transpose(1, 2)
        q, _ = apply_rope_fn(q, q, cos.index_select(1, r), sin.index_select(1, r))
        q = q[0].float().reshape(kv_heads, groups * r.numel(), head_dim)
        logits = (q @ kt).view(kv_heads, groups, r.numel(), seq_len) / math.sqrt(head_dim)
        logits.masked_fill_(key_positions > r[:, None], -torch.inf)
        rows_out.append(logits.softmax(dim=-1).index_select(-1, vis_cols).mean((0, 1)))

    attn_rows = torch.cat(rows_out, dim=0)
    if return_dart_states:
        return attn_rows, normed, k
    return attn_rows


def build_keep_indices(seq_len: int, vis_cols: torch.Tensor, local_keep: torch.Tensor) -> torch.Tensor:
    """Build sorted global token indices keeping all non-visual tokens plus selected visual tokens."""
    vis_mask = torch.zeros(seq_len, dtype=torch.bool, device=vis_cols.device)
    vis_mask[vis_cols] = True
    keep_mask = ~vis_mask
    keep_mask[vis_cols.index_select(0, local_keep)] = True
    return keep_mask.nonzero(as_tuple=False).squeeze(1)


def compute_gqa_key_states(
    decoder_layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    apply_rope_fn: Callable,
) -> torch.Tensor:
    """Compute post-RoPE key states [1, kv_heads, seq_len, head_dim] for a decoder layer."""
    attn = decoder_layer.self_attn
    seq_len = hidden_states.shape[1]
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        head_dim = hidden_states.shape[-1] // attn.config.num_attention_heads
    cos, sin = position_embeddings
    normed = decoder_layer.input_layernorm(hidden_states)
    k = attn.k_proj(normed).view(1, seq_len, -1, head_dim)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)
    k = k.transpose(1, 2)
    _, k = apply_rope_fn(k, k, cos, sin)
    return k


def get_cache_keys(past_key_values, layer_idx: int) -> torch.Tensor | None:
    """Extract cached key tensor for `layer_idx` across transformers 4.x and 5.x DynamicCache."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "key_cache") and layer_idx < len(past_key_values.key_cache):
        return past_key_values.key_cache[layer_idx]
    if hasattr(past_key_values, "layers") and layer_idx < len(past_key_values.layers):
        layer_obj = past_key_values.layers[layer_idx]
        if hasattr(layer_obj, "keys"):
            return layer_obj.keys
    return None


def dispatch_visual_selection(
    cfg: PrunerConfig,
    *,
    visual_hidden: torch.Tensor,
    input_visual_embeds: torch.Tensor,
    query_embeds: torch.Tensor,
    query_scores: torch.Tensor | None,
    fastv_scores: torch.Tensor | None,
    dart_normed: torch.Tensor | None,
    dart_key_states: torch.Tensor | None,
    vis_cols: torch.Tensor | None,
    text_start: int | None,
    k: int,
    dpp_solver: CUDAGraphDPPSolver | None = None,
    return_tensor_fallbacks: bool = False,
) -> tuple[torch.Tensor, int | torch.Tensor, dict[str, object]]:
    """Select k local visual token indices in [0, N_vis) for any configured paper method."""
    device = visual_hidden.device
    fallbacks: int | torch.Tensor = torch.zeros((), device=device, dtype=torch.long) if return_tensor_fallbacks else 0
    telemetry: dict[str, object] = {}
    method = normalize_method_name(cfg.method)
    active_solver = dpp_solver if cfg.use_dpp_graph else None

    if method == "divprune":
        local = select_divprune(input_visual_embeds, k)
    elif method == "cdpruner_l0":
        local, fallbacks = select_cdpruner_l0(
            input_visual_embeds,
            query_embeds,
            k,
            eps=cfg.dpp_eps,
            pre_eps_norm=cfg.cdpruner_pre_eps_norm,
            solver=active_solver,
            return_tensor_fallbacks=return_tensor_fallbacks,
        )
    elif method in FASTV_METHODS:
        if fastv_scores is None:
            raise ValueError(f"Method {method!r} requires fastv_scores from layer l-1.")
        local = select_topk(fastv_scores, k)
    elif method == "dart":
        if dart_normed is None or dart_key_states is None or vis_cols is None or text_start is None:
            raise ValueError("dart requires llm-normed hidden states, previous-layer key states, vis_cols, and text_start.")
        local = select_dart(dart_normed, dart_key_states, vis_cols, text_start, k)
    else:
        if query_scores is None:
            raise ValueError(f"Method {method!r} requires shallow query-to-vision scores.")
        if method == "topk":
            local = select_topk(query_scores, k)
            if cfg.keep_ratio == 0.125:
                telemetry["attention"] = query_scores.detach()
        elif method == "agilepruner":
            local = select_agilepruner(visual_hidden, query_scores, k)
        elif method in {"dpp_minmax", "dpp_midrank", "dpp_custom"}:
            local, fallbacks = select_dpp(
                visual_hidden,
                query_scores,
                k,
                calibration=cfg.effective_calibration(),
                eps=cfg.dpp_eps,
                tau=cfg.dpp_tau,
                solver=active_solver,
                return_tensor_fallbacks=return_tensor_fallbacks,
                source_minmax=cfg.score_source in SOURCE_LAYERS,
            )
        elif method in {"mmr_minmax_a50", "mmr_midrank_a50", "mmr_custom"}:
            local = select_mmr(
                visual_hidden,
                query_scores,
                k,
                alpha=cfg.effective_mmr_alpha(),
                calibration=cfg.effective_calibration(),
                streaming=cfg.mmr_streaming,
                source_minmax=cfg.score_source in SOURCE_LAYERS,
            )
        elif method in SCOPE_METHODS:
            local = select_scope(
                visual_hidden,
                query_scores,
                k,
                calibration=cfg.effective_calibration(),
                tensor_index=cfg.scope_tensor_index,
                eps=cfg.dpp_eps,
            )
        else:
            raise ValueError(f"Unsupported method: {method!r}")

    if cfg.trace_selection:
        if method != "mmr_midrank_a50" or cfg.keep_ratio != .25 or query_scores is None:
            raise ValueError("Paired traces require MMR at 25% retention")
        from ..spacing import trace_dpp, trace_mmr
        telemetry["mmr"] = trace_mmr(visual_hidden, query_scores, k)
        telemetry["dpp"] = trace_dpp(visual_hidden, query_scores, k)
    return local.sort().values, fallbacks, telemetry
