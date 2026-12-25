"""Backbone-specific decoder hooks and inference loaders for Qwen2.5-VL, Qwen3-VL, InternVL3.5, and LLaVA-NeXT."""

from __future__ import annotations

from functools import wraps
import inspect
import math
import time

from PIL import Image
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoProcessor, AutoTokenizer, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast

from ..data import PROMPT_SUFFIX, build_prompt
from ..selectors import CUDAGraphDPPSolver
from .common import (
    FASTV_METHODS,
    L0_METHODS,
    SOURCE_LAYERS,
    PrunerConfig,
    build_keep_indices,
    compute_gqa_attention_rows,
    compute_gqa_key_states,
    dispatch_visual_selection,
    extract_query_rows,
    get_cache_keys,
    normalize_method_name,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_DROP_FWD_KWARGS = frozenset({"cache_position", "cache", "past_key_values", "past_key_value"})


def _cache_kwarg_name(fn, default: str = "past_key_values") -> str:
    """Return the KV-cache keyword accepted by ``fn`` across Transformers 4.51--5.27+."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return default
    for name in ("cache", "past_key_values", "past_key_value"):
        if name in params:
            return name
    return default


def _make_output_with_past(last_hidden_state, past_key_values):
    key = _cache_kwarg_name(BaseModelOutputWithPast.__init__, default="past_key_values")
    return BaseModelOutputWithPast(last_hidden_state=last_hidden_state, **{key: past_key_values})


def _internvl_build_transform(input_size: int = 448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _internvl_dynamic_preprocess(
    image: Image.Image, *, min_num: int = 1, max_num: int = 6, image_size: int = 448, use_thumbnail: bool = True
) -> list[Image.Image]:
    orig_w, orig_h = image.size
    aspect = orig_w / orig_h
    ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    best_diff = float("inf")
    best_ratio = (1, 1)
    area = orig_w * orig_h
    for ratio in ratios:
        diff = abs(aspect - ratio[0] / ratio[1])
        if diff < best_diff or (diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]):
            best_diff = diff
            best_ratio = ratio
    tw, th = image_size * best_ratio[0], image_size * best_ratio[1]
    resized = image.resize((tw, th))
    cols = tw // image_size
    tiles = [
        resized.crop(((i % cols) * image_size, (i // cols) * image_size, (i % cols + 1) * image_size, (i // cols + 1) * image_size))
        for i in range(best_ratio[0] * best_ratio[1])
    ]
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def _suffix_token_lists(tokenizer) -> list[list[int]]:
    lists = [tokenizer.encode(s, add_special_tokens=False) for s in PROMPT_SUFFIX.values()]
    lists += [tokenizer.encode("\n" + s, add_special_tokens=False) for s in PROMPT_SUFFIX.values()]
    return lists


# Published Qwen2.5-VL-7B HAWK head scores, peppery77/HAWK commit 3af2071.
_HAWK_RAW = (
    0.0875, 0.3000, 0.0480, 0.0321, 0.0104, 0.0102, 0.0336, 0.0460,
    0.0540, 0.0472, 0.0234, 0.0537, 0.0109, 0.0573, 0.0276, 0.0403,
    0.0429, 0.0352, 0.0162, 0.0519, 0.0553, 0.0266, 0.0222, 0.0480,
    0.0337, 0.0250, 0.0000, 0.0224,
)
_HAWK_WEIGHTS = tuple(w / sum(_HAWK_RAW) for w in _HAWK_RAW)


def _qwen25_hawk_scores(layer, embeddings, query_rows, vis_cols):
    """Layer-0 pre-RoPE HAWK logits averaged over the entire user text."""
    attn = layer.self_attn
    rows = torch.tensor(query_rows, device=embeddings.device, dtype=torch.long)
    q_input = layer.input_layernorm(embeddings.index_select(1, rows))
    k_input = layer.input_layernorm(embeddings.index_select(1, vis_cols))
    kv_heads, groups, dim = attn.num_key_value_heads, attn.num_key_value_groups, attn.head_dim
    heads = kv_heads * groups
    q = attn.q_proj(q_input).view(1, rows.numel(), heads, dim).transpose(1, 2)
    k = attn.k_proj(k_input).view(1, vis_cols.numel(), kv_heads, dim).transpose(1, 2)
    k = k.repeat_interleave(groups, dim=1)
    scores = ((q @ k.transpose(2, 3)) / math.sqrt(dim)).mean(dim=2)
    scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    # Normalize each head in model precision before accumulating in FP32.
    scores = torch.nn.functional.normalize(scores, dim=-1).float()
    weights = (_HAWK_WEIGHTS if heads == len(_HAWK_WEIGHTS) else (1.0 / heads,) * heads)
    return (scores * scores.new_tensor(weights).view(1, -1, 1)).sum(dim=1).squeeze(0)


def _qwen25_attention_rows(
    decoder_layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    query_rows: list[int],
    vis_cols: torch.Tensor,
    mrope_section: list[int],
    *,
    return_dart_states: bool = False,
):
    """Exact Qwen2.5-VL M-RoPE causal GQA softmax attention from query_rows to vis_cols."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

    def apply_mrope(q, k, cos, sin):
        return apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section)

    attn = decoder_layer.self_attn
    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    head_dim = attn.head_dim
    cos, sin = position_embeddings  # [3, 1, seq_len, head_dim]
    normed = decoder_layer.input_layernorm(hidden_states)
    k = attn.k_proj(normed).view(1, seq_len, -1, head_dim).transpose(1, 2)
    _, k = apply_mrope(k, k, cos, sin)

    kv_heads = k.shape[1]
    q_heads = attn.q_proj.out_features // head_dim
    groups = q_heads // kv_heads
    kt = k[0].float().transpose(1, 2)
    key_positions = torch.arange(seq_len, device=device)

    rows_out = []
    for offset in range(0, len(query_rows), 32):
        r = torch.tensor(query_rows[offset : offset + 32], device=device, dtype=torch.long)
        q = attn.q_proj(normed.index_select(1, r)).view(1, r.numel(), -1, head_dim).transpose(1, 2)
        q, _ = apply_mrope(q, q, cos.index_select(2, r), sin.index_select(2, r))
        q = q[0].float().reshape(kv_heads, groups * r.numel(), head_dim)
        logits = (q @ kt).view(kv_heads, groups, r.numel(), seq_len) / math.sqrt(head_dim)
        logits.masked_fill_(key_positions > r[:, None], -torch.inf)
        rows_out.append(logits.softmax(dim=-1).index_select(-1, vis_cols).mean((0, 1)))

    attn_rows = torch.cat(rows_out, dim=0)
    if return_dart_states:
        return attn_rows, normed, k
    return attn_rows


def _qwen25_key_states(
    decoder_layer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    mrope_section: list[int],
) -> torch.Tensor:
    """Compute post-M-RoPE key states [1, kv_heads, seq_len, head_dim] for Qwen2.5-VL."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

    attn = decoder_layer.self_attn
    seq_len = hidden_states.shape[1]
    head_dim = attn.head_dim
    cos, sin = position_embeddings
    normed = decoder_layer.input_layernorm(hidden_states)
    k = attn.k_proj(normed).view(1, seq_len, -1, head_dim).transpose(1, 2)
    _, k = apply_multimodal_rotary_pos_emb(k, k, cos, sin, mrope_section)
    return k


class _BasePruner:
    cdpruner_pre_eps_norm: bool = False

    def __init__(
        self,
        model,
        tokenizer,
        *,
        default_prune_layer: int = 2,
        num_layers: int | None = None,
        use_dpp_graph: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.default_prune_layer = default_prune_layer
        self.num_layers = num_layers
        self.use_dpp_graph = bool(use_dpp_graph)
        self._dpp_solver = CUDAGraphDPPSolver()
        self.cfg = PrunerConfig(
            method="full",
            keep_ratio=1.0,
            prune_layer=default_prune_layer,
            use_dpp_graph=self.use_dpp_graph,
            cdpruner_pre_eps_norm=self.cdpruner_pre_eps_norm,
        )
        self.active_layout: tuple[list[int], list[int]] | None = None
        self.save_indices = False
        self.last_stats: dict = {}
        self.suffix_token_lists = _suffix_token_lists(tokenizer)

    def _select_query_rows(self, ids: list[int], vis_end: int, stop: int, method: str) -> list[int]:
        cfg = getattr(self, "cfg", None)
        if getattr(cfg, "score_source", "query") == "hawk":
            # Include the benchmark answer instruction and all whitespace, without a 32-token cap.
            if not vis_end < stop < len(ids):
                raise ValueError("HAWK requires a nonempty user span and the Qwen2.5-VL assistant suffix")
            return list(range(vis_end, stop))
        norm_method = normalize_method_name(method)
        # Match paper evaluation protocol: Qwen2.5-VL CDPruner averages all clean query tokens,
        # while Qwen3-VL / InternVL3.5 / LLaVA-NeXT cap clean query rows at 32.
        max_q = 10**9 if (norm_method == "cdpruner_l0" and isinstance(self, Qwen25VLPruner)) else 32
        paper_span = getattr(cfg, "paper_query_span", False)
        suffixes = self.suffix_token_lists[:len(PROMPT_SUFFIX)] if paper_span else self.suffix_token_lists
        return extract_query_rows(ids, vis_end, stop, self.tokenizer, suffixes,
                                  max_rows=max_q, trim_whitespace=not paper_span)

    def finalize_stats(self) -> dict:
        stats = dict(self.last_stats)
        fb = stats.get("dpp_fallbacks", 0)
        if isinstance(fb, torch.Tensor):
            stats["dpp_fallbacks"] = int(fb.item())
        return stats

    def configure(
        self,
        method: str = "full",
        keep_ratio: float = 1.0,
        *,
        prune_layer: int | None = None,
        calibration: str = "midrank",
        mmr_alpha: float = 0.50,
        mmr_streaming: bool = False,
        use_dpp_graph: bool | None = None,
        score_source: str = "query",
    ) -> None:
        norm_method = normalize_method_name(method)
        if score_source in SOURCE_LAYERS:
            if not isinstance(self, Qwen25VLPruner):
                raise ValueError("FastV and HAWK score comparisons require Qwen2.5-VL")
            layer = SOURCE_LAYERS[score_source] if prune_layer is None else int(prune_layer)
        elif norm_method in L0_METHODS:
            layer = 0
        else:
            layer = self.default_prune_layer if prune_layer is None else int(prune_layer)
        if use_dpp_graph is not None:
            self.use_dpp_graph = bool(use_dpp_graph)
        self.cfg = PrunerConfig(
            method=norm_method,
            score_source=score_source,
            keep_ratio=float(keep_ratio),
            prune_layer=layer,
            calibration=calibration,
            mmr_alpha=float(mmr_alpha),
            mmr_streaming=bool(mmr_streaming),
            use_dpp_graph=self.use_dpp_graph,
            cdpruner_pre_eps_norm=self.cdpruner_pre_eps_norm,
        )
        self.cfg.validate(num_layers=self.num_layers)
        self._dpp_solver.reset()

    @staticmethod
    def _validate_contract(inputs_embeds: torch.Tensor, attention_mask, past_key_values) -> None:
        if inputs_embeds.shape[0] != 1:
            raise ValueError("Pruned inference requires batch_size == 1.")
        if attention_mask is not None and attention_mask.ndim == 2 and not bool((attention_mask == 1).all().item()):
            raise ValueError("Pruned inference requires unpadded attention_mask.")
        if past_key_values is not None and not isinstance(past_key_values, DynamicCache):
            raise ValueError("Pruned inference requires DynamicCache.")

    def _select_visual_tokens(
        self,
        vis_cols: torch.Tensor,
        text_start: int,
        k: int,
        query_rows: list[int],
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
        query_scores: torch.Tensor | None,
        fastv_scores: torch.Tensor | None,
        dart_normed: torch.Tensor | None,
        dart_key_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        device = hidden_states.device
        q_idx = torch.tensor(query_rows, device=device, dtype=torch.long)
        local, fb, tel = dispatch_visual_selection(
            self.cfg,
            visual_hidden=hidden_states[0].index_select(0, vis_cols),
            input_visual_embeds=inputs_embeds[0].index_select(0, vis_cols),
            query_embeds=inputs_embeds[0].index_select(0, q_idx),
            query_scores=query_scores,
            fastv_scores=fastv_scores,
            dart_normed=dart_normed,
            dart_key_states=dart_key_states,
            vis_cols=vis_cols,
            text_start=text_start,
            k=k,
            dpp_solver=self._dpp_solver,
            return_tensor_fallbacks=True,
        )
        fb_t = fb if isinstance(fb, torch.Tensor) else torch.tensor(fb, device=device, dtype=torch.long)
        if self.save_indices:
            self.last_stats["selected"] = local.detach()
        return local, fb_t, tel


class Qwen25VLPruner(_BasePruner):
    """Layer-l visual token pruner for Qwen2.5-VL (transformers==4.51.3)."""

    # Matches Qwen2.5-VL reference harness pre-epsilon Min-Max normalization for CDPruner-L0.
    cdpruner_pre_eps_norm: bool = True

    def __init__(
        self,
        model,
        tokenizer,
        *,
        default_prune_layer: int = 2,
        use_dpp_graph: bool = False,
    ):
        super().__init__(
            model,
            tokenizer,
            default_prune_layer=default_prune_layer,
            num_layers=len(model.model.layers),
            use_dpp_graph=use_dpp_graph,
        )
        self._install()

    def _install(self) -> None:
        llm = self.model.model
        orig_forward = llm.forward
        mrope_section = list(self.model.config.rope_scaling["mrope_section"])
        orig_cache_key = _cache_kwarg_name(orig_forward, default="past_key_values")

        @wraps(orig_forward)
        def wrapped_forward(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            if past_key_values is None and cache is not None:
                past_key_values = cache
            layout = self.active_layout
            pruned_meta = getattr(past_key_values, "_visual_pruning", None)
            if (layout is None and pruned_meta is None) or self.cfg.method == "full" or self.cfg.keep_ratio >= 1.0:
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **{orig_cache_key: past_key_values},
                    **kwargs,
                )

            if inputs_embeds is None:
                inputs_embeds = llm.embed_tokens(input_ids)
            if use_cache and past_key_values is None:
                past_key_values = DynamicCache()
            self._validate_contract(inputs_embeds, attention_mask, past_key_values)

            q_len = inputs_embeds.shape[1]
            rope_deltas = getattr(past_key_values, "_visual_rope_deltas", None) if past_key_values is not None else None
            if pruned_meta is not None and q_len == 1 and past_key_values is not None:
                logical_pos = past_key_values.get_seq_length(0) + (pruned_meta[1] if pruned_meta[0] == 0 else 0)
                position_ids = torch.full((3, 1, 1), logical_pos, device=inputs_embeds.device, dtype=torch.long)
                if rope_deltas is not None:
                    position_ids = position_ids + rope_deltas.to(device=inputs_embeds.device, dtype=torch.long).view(1, 1, 1)
            elif position_ids is None:
                past_seen = past_key_values.get_seq_length(0) if past_key_values is not None else 0
                if pruned_meta is not None and pruned_meta[0] == 0:
                    past_seen += pruned_meta[1]
                position_ids = (torch.arange(q_len, device=inputs_embeds.device) + past_seen).view(1, 1, -1).expand(3, 1, -1)
                if rope_deltas is not None:
                    position_ids = position_ids + rope_deltas.to(device=inputs_embeds.device, dtype=torch.long).view(1, 1, 1)

            fwd_kwargs = {k: v for k, v in kwargs.items() if k not in _DROP_FWD_KWARGS}
            hidden_states = inputs_embeds
            position_embeddings = llm.rotary_emb(hidden_states, position_ids)
            fastv_scores = None
            prev_keys = None
            vis_cols = None
            vis_cols_list: list[int] = []
            query_rows: list[int] = []
            cut_layer = self.cfg.prune_layer
            if layout is not None:
                vis_cols_list, query_rows = layout
                vis_cols = torch.tensor(vis_cols_list, device=hidden_states.device, dtype=torch.long)
                self.active_layout = None

            def _append_causal_mask(past_len: int, cur_len: int) -> torch.Tensor | None:
                if past_len == 0 or cur_len == 1:
                    return None
                q_pos = torch.arange(past_len, past_len + cur_len, device=hidden_states.device)
                k_pos = torch.arange(past_len + cur_len, device=hidden_states.device)
                blocked = k_pos[None, :] > q_pos[:, None]
                return torch.zeros_like(blocked, dtype=hidden_states.dtype).masked_fill(
                    blocked, torch.finfo(hidden_states.dtype).min
                )[None, None]

            for layer_idx, decoder_layer in enumerate(llm.layers):
                if vis_cols is not None and layer_idx == cut_layer - 1 and (
                    self.cfg.method in FASTV_METHODS or self.cfg.score_source == "fastv"
                ):
                    fastv_scores = _qwen25_attention_rows(
                        decoder_layer, hidden_states, position_embeddings, [hidden_states.shape[1] - 1], vis_cols, mrope_section
                    )[0]
                if vis_cols is not None and self.cfg.method == "dart" and layer_idx == cut_layer - 1 and past_key_values is None:
                    prev_keys = _qwen25_key_states(decoder_layer, hidden_states, position_embeddings, mrope_section)

                if vis_cols is not None and layer_idx == cut_layer:
                    n_vis = vis_cols.numel()
                    k = max(1, min(n_vis, round(n_vis * self.cfg.keep_ratio)))
                    self.last_stats.update(n_vis_orig=n_vis, n_vis_kept=k, dpp_fallbacks=0)
                    if k < n_vis:
                        q_scores = None
                        dart_normed = None
                        dart_key_states = None
                        if self.cfg.method == "dart":
                            dart_key_states = prev_keys if prev_keys is not None else get_cache_keys(past_key_values, cut_layer - 1)
                            dart_normed = llm.norm(hidden_states)
                        elif self.cfg.score_source == "fastv":
                            q_scores = fastv_scores
                        elif self.cfg.score_source == "hawk":
                            q_scores = _qwen25_hawk_scores(decoder_layer, inputs_embeds, query_rows, vis_cols)
                        elif self.cfg.method not in L0_METHODS and self.cfg.method not in FASTV_METHODS:
                            q_scores = _qwen25_attention_rows(
                                decoder_layer,
                                hidden_states,
                                position_embeddings,
                                query_rows,
                                vis_cols,
                                mrope_section,
                            ).mean(0)
                        local_keep, fallbacks, telemetry = self._select_visual_tokens(
                            vis_cols,
                            vis_cols_list[-1] + 1,
                            k,
                            query_rows,
                            hidden_states,
                            inputs_embeds,
                            q_scores,
                            fastv_scores,
                            dart_normed,
                            dart_key_states,
                        )
                        self.last_stats["dpp_fallbacks"] = fallbacks
                        if telemetry:
                            self.last_stats["telemetry"] = telemetry
                        orig_seq = hidden_states.shape[1]
                        keep = build_keep_indices(orig_seq, vis_cols, local_keep)
                        removed = orig_seq - keep.numel()
                        hidden_states = hidden_states.index_select(1, keep)
                        position_embeddings = tuple(x.index_select(2, keep) for x in position_embeddings)
                        position_ids = position_ids.index_select(2, keep)
                        if past_key_values is not None and removed > 0:
                            past_key_values._visual_pruning = (cut_layer, removed)
                            inner = getattr(self.model, "model", None)
                            rd = getattr(inner, "rope_deltas", None) if inner is not None else None
                            if rd is None:
                                rd = getattr(self.model, "rope_deltas", None)
                            if rd is not None:
                                past_key_values._visual_rope_deltas = rd.detach().clone()

                past_len_layer = (
                    past_key_values.get_seq_length(layer_idx)
                    if (past_key_values is not None and pruned_meta is not None and q_len > 1)
                    else 0
                )
                layer_mask = _append_causal_mask(past_len_layer, hidden_states.shape[1]) if past_len_layer > 0 else None
                layer_cache_key = _cache_kwarg_name(decoder_layer.forward, default="past_key_value")
                layer_out = decoder_layer(
                    hidden_states,
                    attention_mask=layer_mask,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                    **{layer_cache_key: past_key_values},
                    **fwd_kwargs,
                )
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            hidden_states = llm.norm(hidden_states)
            return _make_output_with_past(hidden_states, past_key_values)

        llm.forward = wrapped_forward


class Qwen3VLPruner(_BasePruner):
    """Layer-l visual token pruner for Qwen3-VL with DeepStack visual embedding alignment."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        default_prune_layer: int = 2,
        use_dpp_graph: bool = False,
    ):
        super().__init__(
            model,
            tokenizer,
            default_prune_layer=default_prune_layer,
            num_layers=len(model.model.language_model.layers),
            use_dpp_graph=use_dpp_graph,
        )
        self._install()

    def _install(self) -> None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb as qwen3_vl_apply_rope

        llm = self.model.model.language_model
        orig_forward = llm.forward
        orig_cache_key = _cache_kwarg_name(orig_forward, default="past_key_values")

        @wraps(orig_forward)
        def wrapped_forward(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            **kwargs,
        ):
            if past_key_values is None and cache is not None:
                past_key_values = cache
            layout = self.active_layout
            pruned_meta = getattr(past_key_values, "_visual_pruning", None)
            if (layout is None and pruned_meta is None) or self.cfg.method == "full" or self.cfg.keep_ratio >= 1.0:
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    **{orig_cache_key: past_key_values},
                    **kwargs,
                )

            if inputs_embeds is None:
                inputs_embeds = llm.embed_tokens(input_ids)
            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=llm.config)
            self._validate_contract(inputs_embeds, attention_mask, past_key_values)

            q_len = inputs_embeds.shape[1]
            if position_ids is None:
                past_seen = past_key_values.get_seq_length(0) if past_key_values is not None else 0
                if pruned_meta is not None and pruned_meta[0] == 0:
                    past_seen += pruned_meta[1]
                position_ids = (torch.arange(q_len, device=inputs_embeds.device) + past_seen).view(1, 1, -1).expand(4, 1, -1)
            elif position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

            text_position_ids = position_ids[0] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else None
            mrope_pos = position_ids[1:] if text_position_ids is not None else position_ids
            fwd_kwargs = {k: v for k, v in kwargs.items() if k not in _DROP_FWD_KWARGS}

            hidden_states = inputs_embeds
            position_embeddings = llm.rotary_emb(hidden_states, mrope_pos)
            fastv_scores = None
            prev_keys = None
            vis_cols = None
            vis_cols_list: list[int] = []
            query_rows: list[int] = []
            cut_layer = self.cfg.prune_layer
            if layout is not None:
                vis_cols_list, query_rows = layout
                vis_cols = torch.tensor(vis_cols_list, device=hidden_states.device, dtype=torch.long)
                self.active_layout = None

            for layer_idx, decoder_layer in enumerate(llm.layers):
                if vis_cols is not None and self.cfg.method in FASTV_METHODS and layer_idx == cut_layer - 1:
                    fastv_scores = compute_gqa_attention_rows(
                        decoder_layer, hidden_states, position_embeddings, [hidden_states.shape[1] - 1], vis_cols, qwen3_vl_apply_rope
                    )[0]
                if vis_cols is not None and self.cfg.method == "dart" and layer_idx == cut_layer - 1 and past_key_values is None:
                    prev_keys = compute_gqa_key_states(decoder_layer, hidden_states, position_embeddings, qwen3_vl_apply_rope)

                if vis_cols is not None and layer_idx == cut_layer:
                    n_vis = vis_cols.numel()
                    k = max(1, min(n_vis, round(n_vis * self.cfg.keep_ratio)))
                    self.last_stats.update(n_vis_orig=n_vis, n_vis_kept=k, dpp_fallbacks=0)
                    if k < n_vis:
                        q_scores = None
                        dart_normed = None
                        dart_key_states = None
                        if self.cfg.method == "dart":
                            dart_key_states = prev_keys if prev_keys is not None else get_cache_keys(past_key_values, cut_layer - 1)
                            dart_normed = llm.norm(hidden_states)
                        elif self.cfg.method not in L0_METHODS and self.cfg.method not in FASTV_METHODS:
                            q_scores = compute_gqa_attention_rows(
                                decoder_layer,
                                hidden_states,
                                position_embeddings,
                                query_rows,
                                vis_cols,
                                qwen3_vl_apply_rope,
                            ).mean(0)
                        local_keep, fallbacks, telemetry = self._select_visual_tokens(
                            vis_cols,
                            vis_cols_list[-1] + 1,
                            k,
                            query_rows,
                            hidden_states,
                            inputs_embeds,
                            q_scores,
                            fastv_scores,
                            dart_normed,
                            dart_key_states,
                        )
                        self.last_stats["dpp_fallbacks"] = fallbacks
                        if telemetry:
                            self.last_stats["telemetry"] = telemetry
                        orig_seq = hidden_states.shape[1]
                        keep = build_keep_indices(orig_seq, vis_cols, local_keep)
                        removed = orig_seq - keep.numel()
                        hidden_states = hidden_states.index_select(1, keep)
                        position_embeddings = tuple(x.index_select(1, keep) for x in position_embeddings)
                        if text_position_ids is not None:
                            text_position_ids = text_position_ids.index_select(1, keep)
                        if visual_pos_masks is not None:
                            visual_pos_masks = visual_pos_masks.index_select(1, keep)
                        if deepstack_visual_embeds is not None:
                            deepstack_visual_embeds = [emb.index_select(0, local_keep) for emb in deepstack_visual_embeds]
                        if past_key_values is not None and removed > 0:
                            past_key_values._visual_pruning = (cut_layer, removed)
                            inner = getattr(self.model, "model", None)
                            rd = getattr(inner, "rope_deltas", None) if inner is not None else None
                            if rd is None:
                                rd = getattr(self.model, "rope_deltas", None)
                            if rd is not None:
                                past_key_values._visual_rope_deltas = rd.detach().clone()

                layer_cache_key = _cache_kwarg_name(decoder_layer.forward, default="past_key_values")
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=text_position_ids,
                    position_embeddings=position_embeddings,
                    **{layer_cache_key: past_key_values},
                    **fwd_kwargs,
                )
                if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                    hidden_states = llm._deepstack_process(hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx])

            hidden_states = llm.norm(hidden_states)
            return _make_output_with_past(hidden_states, past_key_values)

        llm.forward = wrapped_forward


class InternVL35Pruner(_BasePruner):
    """Layer-l visual token pruner for InternVL3.5 (Qwen3 decoder + dynamic 448x448 tiling)."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        default_prune_layer: int = 2,
        use_dpp_graph: bool = False,
    ):
        super().__init__(
            model,
            tokenizer,
            default_prune_layer=default_prune_layer,
            num_layers=int(model.language_model.model.config.num_hidden_layers),
            use_dpp_graph=use_dpp_graph,
        )
        self._install()

    def _install(self) -> None:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qwen3_apply_rope

        llm = self.model.language_model.model
        orig_forward = llm.forward

        orig_cache_key = _cache_kwarg_name(orig_forward, default="past_key_values")

        @wraps(orig_forward)
        def wrapped_forward(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            if past_key_values is None and cache is not None:
                past_key_values = cache
            layout = self.active_layout
            pruned_meta = getattr(past_key_values, "_visual_pruning", None)
            if (layout is None and pruned_meta is None) or self.cfg.method == "full" or self.cfg.keep_ratio >= 1.0:
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **{orig_cache_key: past_key_values},
                    **kwargs,
                )

            if inputs_embeds is None:
                inputs_embeds = llm.embed_tokens(input_ids)
            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=llm.config)
            self._validate_contract(inputs_embeds, attention_mask, past_key_values)

            q_len = inputs_embeds.shape[1]
            if position_ids is None:
                past_seen = past_key_values.get_seq_length(0) if past_key_values is not None else 0
                if pruned_meta is not None and pruned_meta[0] == 0:
                    past_seen += pruned_meta[1]
                position_ids = (torch.arange(q_len, device=inputs_embeds.device) + past_seen).unsqueeze(0)
            elif pruned_meta is not None and pruned_meta[0] == 0 and q_len == 1:
                logical_pos = past_key_values.get_seq_length(0) + pruned_meta[1]
                position_ids = torch.full((1, 1), logical_pos, device=inputs_embeds.device, dtype=torch.long)

            fwd_kwargs = {k: v for k, v in kwargs.items() if k not in _DROP_FWD_KWARGS}
            hidden_states = inputs_embeds
            position_embeddings = llm.rotary_emb(hidden_states, position_ids)
            fastv_scores = None
            prev_keys = None
            vis_cols = None
            vis_cols_list: list[int] = []
            query_rows: list[int] = []
            cut_layer = self.cfg.prune_layer
            if layout is not None:
                vis_cols_list, query_rows = layout
                vis_cols = torch.tensor(vis_cols_list, device=hidden_states.device, dtype=torch.long)
                self.active_layout = None

            def _append_causal_mask(past_len: int, cur_len: int) -> torch.Tensor | None:
                if past_len == 0 or cur_len == 1:
                    return None
                q_pos = torch.arange(past_len, past_len + cur_len, device=hidden_states.device)
                k_pos = torch.arange(past_len + cur_len, device=hidden_states.device)
                blocked = k_pos[None, :] > q_pos[:, None]
                return torch.zeros_like(blocked, dtype=hidden_states.dtype).masked_fill(
                    blocked, torch.finfo(hidden_states.dtype).min
                )[None, None]

            for layer_idx, decoder_layer in enumerate(llm.layers[: llm.config.num_hidden_layers]):
                if vis_cols is not None and self.cfg.method in FASTV_METHODS and layer_idx == cut_layer - 1:
                    fastv_scores = compute_gqa_attention_rows(
                        decoder_layer, hidden_states, position_embeddings, [hidden_states.shape[1] - 1], vis_cols, qwen3_apply_rope
                    )[0]
                if vis_cols is not None and self.cfg.method == "dart" and layer_idx == cut_layer - 1 and past_key_values is None:
                    prev_keys = compute_gqa_key_states(decoder_layer, hidden_states, position_embeddings, qwen3_apply_rope)

                if vis_cols is not None and layer_idx == cut_layer:
                    n_vis = vis_cols.numel()
                    k = max(1, min(n_vis, round(n_vis * self.cfg.keep_ratio)))
                    self.last_stats.update(n_vis_orig=n_vis, n_vis_kept=k, dpp_fallbacks=0)
                    if k < n_vis:
                        q_scores = None
                        dart_normed = None
                        dart_key_states = None
                        if self.cfg.method == "dart":
                            dart_key_states = prev_keys if prev_keys is not None else get_cache_keys(past_key_values, cut_layer - 1)
                            dart_normed = llm.norm(hidden_states)
                        elif self.cfg.method not in L0_METHODS and self.cfg.method not in FASTV_METHODS:
                            q_scores = compute_gqa_attention_rows(
                                decoder_layer,
                                hidden_states,
                                position_embeddings,
                                query_rows,
                                vis_cols,
                                qwen3_apply_rope,
                            ).mean(0)
                        local_keep, fallbacks, telemetry = self._select_visual_tokens(
                            vis_cols,
                            vis_cols_list[-1] + 1,
                            k,
                            query_rows,
                            hidden_states,
                            inputs_embeds,
                            q_scores,
                            fastv_scores,
                            dart_normed,
                            dart_key_states,
                        )
                        self.last_stats["dpp_fallbacks"] = fallbacks
                        if telemetry:
                            self.last_stats["telemetry"] = telemetry
                        orig_seq = hidden_states.shape[1]
                        keep = build_keep_indices(orig_seq, vis_cols, local_keep)
                        removed = orig_seq - keep.numel()
                        hidden_states = hidden_states.index_select(1, keep)
                        position_embeddings = tuple(x.index_select(1, keep) for x in position_embeddings)
                        position_ids = position_ids.index_select(1, keep)
                        if past_key_values is not None and removed > 0:
                            past_key_values._visual_pruning = (cut_layer, removed)
                            inner = getattr(self.model, "model", None)
                            rd = getattr(inner, "rope_deltas", None) if inner is not None else None
                            if rd is None:
                                rd = getattr(self.model, "rope_deltas", None)
                            if rd is not None:
                                past_key_values._visual_rope_deltas = rd.detach().clone()

                layer_cache_key = _cache_kwarg_name(decoder_layer.forward, default="past_key_values")
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    **{layer_cache_key: past_key_values},
                    **fwd_kwargs,
                )

            hidden_states = llm.norm(hidden_states)
            return _make_output_with_past(hidden_states, past_key_values)

        llm.forward = wrapped_forward


class LLaVANeXTPruner(_BasePruner):
    """Layer-l visual token pruner for LLaVA-NeXT-Llama3-8B (CLIP-ViT-L + Llama-3 decoder)."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        default_prune_layer: int = 2,
        use_dpp_graph: bool = False,
    ):
        super().__init__(
            model,
            tokenizer,
            default_prune_layer=default_prune_layer,
            num_layers=int(model.model.language_model.config.num_hidden_layers),
            use_dpp_graph=use_dpp_graph,
        )
        self._install()

    def _install(self) -> None:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_apply_rope

        llm = self.model.model.language_model
        orig_forward = llm.forward
        orig_cache_key = _cache_kwarg_name(orig_forward, default="past_key_values")

        @wraps(orig_forward)
        def wrapped_forward(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            if past_key_values is None and cache is not None:
                past_key_values = cache
            layout = self.active_layout
            pruned_meta = getattr(past_key_values, "_visual_pruning", None)
            if (layout is None and pruned_meta is None) or self.cfg.method == "full" or self.cfg.keep_ratio >= 1.0:
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **{orig_cache_key: past_key_values},
                    **kwargs,
                )

            if inputs_embeds is None:
                inputs_embeds = llm.embed_tokens(input_ids)
            if use_cache and past_key_values is None:
                past_key_values = DynamicCache(config=llm.config)
            self._validate_contract(inputs_embeds, attention_mask, past_key_values)

            q_len = inputs_embeds.shape[1]
            if pruned_meta is not None:
                if q_len != 1:
                    raise ValueError("Pruned Llama continuation requires single-token cached decode.")
                cut_m, removed_m = pruned_meta
                logical_pos = past_key_values.get_seq_length(0) + (removed_m if cut_m == 0 else 0)
                position_ids = torch.full((1, 1), logical_pos, device=inputs_embeds.device, dtype=torch.long)
            elif position_ids is None:
                position_ids = torch.arange(q_len, device=inputs_embeds.device, dtype=torch.long).unsqueeze(0)

            fwd_kwargs = {k: v for k, v in kwargs.items() if k not in _DROP_FWD_KWARGS}
            hidden_states = inputs_embeds
            position_embeddings = llm.rotary_emb(hidden_states, position_ids=position_ids)
            fastv_scores = None
            prev_keys = None
            vis_cols = None
            vis_cols_list: list[int] = []
            query_rows: list[int] = []
            cut_layer = self.cfg.prune_layer
            if layout is not None:
                vis_cols_list, query_rows = layout
                vis_cols = torch.tensor(vis_cols_list, device=hidden_states.device, dtype=torch.long)
                self.active_layout = None

            for layer_idx, decoder_layer in enumerate(llm.layers[: llm.config.num_hidden_layers]):
                if vis_cols is not None and self.cfg.method in FASTV_METHODS and layer_idx == cut_layer - 1:
                    fastv_scores = compute_gqa_attention_rows(
                        decoder_layer, hidden_states, position_embeddings, [hidden_states.shape[1] - 1], vis_cols, llama_apply_rope
                    )[0]
                if vis_cols is not None and self.cfg.method == "dart" and layer_idx == cut_layer - 1 and past_key_values is None:
                    prev_keys = compute_gqa_key_states(decoder_layer, hidden_states, position_embeddings, llama_apply_rope)

                if vis_cols is not None and layer_idx == cut_layer:
                    n_vis = vis_cols.numel()
                    k = max(1, min(n_vis, round(n_vis * self.cfg.keep_ratio)))
                    self.last_stats.update(n_vis_orig=n_vis, n_vis_kept=k, dpp_fallbacks=0)
                    if k < n_vis:
                        q_scores = None
                        dart_normed = None
                        dart_key_states = None
                        if self.cfg.method == "dart":
                            dart_key_states = prev_keys if prev_keys is not None else get_cache_keys(past_key_values, cut_layer - 1)
                            dart_normed = llm.norm(hidden_states)
                        elif self.cfg.method not in L0_METHODS and self.cfg.method not in FASTV_METHODS:
                            q_scores = compute_gqa_attention_rows(
                                decoder_layer,
                                hidden_states,
                                position_embeddings,
                                query_rows,
                                vis_cols,
                                llama_apply_rope,
                            ).mean(0)
                        local_keep, fallbacks, telemetry = self._select_visual_tokens(
                            vis_cols,
                            vis_cols_list[-1] + 1,
                            k,
                            query_rows,
                            hidden_states,
                            inputs_embeds,
                            q_scores,
                            fastv_scores,
                            dart_normed,
                            dart_key_states,
                        )
                        self.last_stats["dpp_fallbacks"] = fallbacks
                        if telemetry:
                            self.last_stats["telemetry"] = telemetry
                        orig_seq = hidden_states.shape[1]
                        keep = build_keep_indices(orig_seq, vis_cols, local_keep)
                        removed = orig_seq - keep.numel()
                        hidden_states = hidden_states.index_select(1, keep)
                        position_embeddings = tuple(x.index_select(1, keep) for x in position_embeddings)
                        position_ids = position_ids.index_select(1, keep)
                        if past_key_values is not None and removed > 0:
                            past_key_values._visual_pruning = (cut_layer, removed)
                            inner = getattr(self.model, "model", None)
                            rd = getattr(inner, "rope_deltas", None) if inner is not None else None
                            if rd is None:
                                rd = getattr(self.model, "rope_deltas", None)
                            if rd is not None:
                                past_key_values._visual_rope_deltas = rd.detach().clone()

                layer_cache_key = _cache_kwarg_name(decoder_layer.forward, default="past_key_values")
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    **{layer_cache_key: past_key_values},
                    **fwd_kwargs,
                )

            hidden_states = llm.norm(hidden_states)
            return _make_output_with_past(hidden_states, past_key_values if use_cache else None)

        llm.forward = wrapped_forward


def build_pruner(
    backbone: str,
    model,
    tokenizer,
    *,
    prune_layer: int = 2,
    use_dpp_graph: bool = False,
) -> _BasePruner:
    kwargs = dict(
        default_prune_layer=prune_layer,
        use_dpp_graph=use_dpp_graph,
    )
    if backbone == "qwen25_vl":
        return Qwen25VLPruner(model, tokenizer, **kwargs)
    if backbone == "qwen3_vl":
        return Qwen3VLPruner(model, tokenizer, **kwargs)
    if backbone == "internvl35":
        return InternVL35Pruner(model, tokenizer, **kwargs)
    if backbone == "llava_next":
        return LLaVANeXTPruner(model, tokenizer, **kwargs)
    raise ValueError(f"Unsupported backbone: {backbone!r}")


def load_backbone(
    backbone: str,
    model_id: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
    max_num_tiles: int = 6,
    min_pixels: int = 256 * 28 * 28,
    max_pixels: int = 1280 * 28 * 28,
):
    """Load an MLLM backbone in bfloat16 SDPA mode."""
    if backbone == "qwen25_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_id, revision=revision, min_pixels=min_pixels, max_pixels=max_pixels)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
        ).eval()
        return (
            model,
            processor,
            processor.tokenizer,
            {
                "image_token_id": model.config.image_token_id,
            },
        )

    if backbone == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_id, revision=revision, min_pixels=min_pixels, max_pixels=max_pixels)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
        ).eval()
        return (
            model,
            processor,
            processor.tokenizer,
            {
                "image_token_id": model.config.image_token_id,
            },
        )

    if backbone == "internvl35":
        from transformers import PreTrainedModel

        # Compatibility shim for upstream InternVLChatModel under transformers>=5.x when post_init() is omitted.
        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True, use_fast=False)
        model = AutoModel.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
            device_map={"": device},
        ).eval()
        model.config._attn_implementation = "sdpa"
        model.language_model.config._attn_implementation = "sdpa"
        for layer in model.language_model.model.layers:
            layer.self_attn.config._attn_implementation = "sdpa"
        img_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        model.img_context_token_id = img_id
        return model, _internvl_build_transform(448), tokenizer, {"img_context_token_id": img_id, "max_num": max_num_tiles}

    if backbone == "llava_next":
        from transformers import LlavaNextForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
        ).eval()
        model.model.language_model.config._attn_implementation = "sdpa"
        for layer in model.model.language_model.layers:
            layer.self_attn.config._attn_implementation = "sdpa"
        return model, processor, processor.tokenizer, {"image_token_id": processor.tokenizer.convert_tokens_to_ids("<image>")}

    raise ValueError(f"Unsupported backbone: {backbone!r}")


@torch.inference_mode()
def predict_one(
    backbone: str,
    model,
    helper,
    tokenizer,
    meta: dict,
    pruner: _BasePruner,
    rec: dict,
    dataset: str,
    *,
    max_new_tokens: int = 24,
) -> tuple[str, dict]:
    """Run deterministic greedy decoding for one benchmark item under the configured pruner."""
    device = next(model.parameters()).device
    prompt = build_prompt(dataset, rec["question"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    if backbone in {"qwen25_vl", "qwen3_vl"}:
        with Image.open(rec["image"]) as im:
            img = im.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            text = helper.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = helper(text=[text], images=[img], return_tensors="pt").to(device)
        ids = inputs["input_ids"][0].tolist()
        img_id = meta["image_token_id"]
        vis_cols = [i for i, tok in enumerate(ids) if tok == img_id]
        asst_suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        stop = len(ids) - len(asst_suffix) if ids[-len(asst_suffix) :] == asst_suffix else len(ids)
        vis_end = vis_cols[-1] + 2 if vis_cols[-1] + 1 < stop else vis_cols[-1] + 1
        query_rows = pruner._select_query_rows(ids, vis_end, stop, pruner.cfg.method)
        pruner.last_stats = {"n_vis_orig": len(vis_cols), "n_vis_kept": len(vis_cols), "dpp_fallbacks": 0}
        pruner.active_layout = (vis_cols, query_rows) if pruner.cfg.method != "full" else None
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        pruner.active_layout = None
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        decode_kwargs = {"clean_up_tokenization_spaces": False} if pruner.cfg.score_source in SOURCE_LAYERS else {}
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True, **decode_kwargs).strip()

    elif backbone == "internvl35":
        with Image.open(rec["image"]) as im:
            tiles = _internvl_dynamic_preprocess(im.convert("RGB"), max_num=meta["max_num"], image_size=448, use_thumbnail=True)
            pixel_values = torch.stack([helper(tile) for tile in tiles]).to(device=device, dtype=torch.bfloat16)
        conv_mod = __import__(model.__class__.__module__.rsplit(".", 1)[0] + ".conversation", fromlist=["get_conv_template"])
        template = conv_mod.get_conv_template(model.template)
        template.system_message = model.system_message
        template.append_message(template.roles[0], "<image>\n" + prompt)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = "<img>" + "<IMG_CONTEXT>" * (model.num_image_token * pixel_values.shape[0]) + "</img>"
        query = query.replace("<image>", image_tokens, 1)
        model_inputs = tokenizer(query, return_tensors="pt")
        input_ids = model_inputs["input_ids"].to(device)
        attention_mask = model_inputs["attention_mask"].to(device)
        ids = input_ids[0].tolist()
        img_id = meta["img_context_token_id"]
        vis_cols = [i for i, tok in enumerate(ids) if tok == img_id]
        asst_suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        stop = len(ids) - len(asst_suffix) if ids[-len(asst_suffix) :] == asst_suffix else len(ids)
        vis_end = vis_cols[-1] + 2 if vis_cols[-1] + 1 < stop else vis_cols[-1] + 1
        query_rows = pruner._select_query_rows(ids, vis_end, stop, pruner.cfg.method)
        pruner.last_stats = {"n_vis_orig": len(vis_cols), "n_vis_kept": len(vis_cols), "dpp_fallbacks": 0}
        pruner.active_layout = (vis_cols, query_rows) if pruner.cfg.method != "full" else None
        eos_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
        out = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=eos_id,
        )
        pruner.active_layout = None
        pred = tokenizer.decode(out[0], skip_special_tokens=True).split(template.sep.strip())[0].strip()

    elif backbone == "llava_next":
        with Image.open(rec["image"]) as im:
            img = im.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = helper.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = helper(text=text, images=img, return_tensors="pt").to(device)
        ids = inputs["input_ids"][0].tolist()
        img_id = meta["image_token_id"]
        vis_cols = [i for i, tok in enumerate(ids) if tok == img_id]
        asst_suffix = tokenizer.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
        stop = len(ids) - len(asst_suffix) if ids[-len(asst_suffix) :] == asst_suffix else len(ids)
        vis_end = vis_cols[-1] + 1
        query_rows = pruner._select_query_rows(ids, vis_end, stop, pruner.cfg.method)
        pruner.last_stats = {"n_vis_orig": len(vis_cols), "n_vis_kept": len(vis_cols), "dpp_fallbacks": 0}
        pruner.active_layout = (vis_cols, query_rows) if pruner.cfg.method != "full" else None
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        pruner.active_layout = None
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    else:
        raise ValueError(f"Unsupported backbone: {backbone!r}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        peak_gb = 0.0
    stats = pruner.finalize_stats()
    stats["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    stats["peak_gb"] = peak_gb
    return pred, stats
