"""Training-free visual token subset selectors (DPP, MMR, SCOPE, Top-k, DivPrune, DART, CDPruner, AgilePruner)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .calibrate import calibrate_scores


def select_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic top-k visual token selection returning sorted indices."""
    n = scores.numel()
    device = scores.device
    if k <= 0 or n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=device, dtype=torch.long)
    order = torch.argsort(scores.float(), descending=True, stable=True)
    return order[:k].sort().values


def solve_dpp_branchfree(
    kernel: torch.Tensor,
    quality: torch.Tensor,
    k: int,
    *,
    tau: float = 1e-10,
    selection_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branch-free FP32 greedy Cholesky Conditional DPP solver (CUDA-Graph capturable).

    Return indices in input order (greedy order for traces) and the fallback count.
    There is no host-device synchronization inside the loop.
    """
    n = quality.shape[0]
    device = kernel.device
    if k <= 0 or n == 0:
        return (
            torch.empty(0, device=device, dtype=torch.long),
            torch.zeros((), device=device, dtype=torch.long),
        )
    if k >= n and not selection_order:
        return (
            torch.arange(n, device=device, dtype=torch.long),
            torch.zeros((), device=device, dtype=torch.long),
        )

    k = min(k, n)
    kernel_f = kernel.float()
    quality_f = quality.float()
    residual = kernel_f.diag().clone()
    chosen = torch.zeros(n, device=device, dtype=torch.bool)
    factors = residual.new_zeros((k, n))
    selected = torch.empty(k, device=device, dtype=torch.long)
    fallbacks = residual.new_zeros((), dtype=torch.long)
    zero_f = residual.new_zeros(())

    for i in range(k):
        use_res = residual.masked_fill(chosen, 0.0).amax() > tau
        fallbacks = fallbacks + (~use_res).long()
        objective = torch.where(use_res, residual, quality_f)
        idx = objective.masked_fill(chosen, -torch.inf).argmax().view(1)
        chosen.scatter_(0, idx, True)
        selected.narrow(0, i, 1).copy_(idx)
        if i + 1 < k:
            pivot = residual.gather(0, idx)
            if i == 0:
                step = kernel_f.index_select(0, idx)[0] / pivot.clamp_min(tau).sqrt()
            else:
                previous = factors[:i]
                col = previous.index_select(1, idx).squeeze(1)
                step = (kernel_f.index_select(0, idx)[0] - col @ previous) / pivot.clamp_min(tau).sqrt()
            step = torch.where(pivot > tau, step, zero_f)
            factors.narrow(0, i, 1).copy_(step.unsqueeze(0))
            residual = (residual - step.square()).clamp_min_(0.0)

    return (selected if selection_order else selected.sort().values), fallbacks


class CUDAGraphDPPSolver:
    """Bit-exact FP32 CUDA Graph cache over `solve_dpp_branchfree` for recurring `(N, k)` shapes.

    Automatically falls back to eager `solve_dpp_branchfree` on CPU, when `k <= 1` or
    `k >= N`, before `min_hits` occurrences of a shape, or once `max_cached` graphs are live.
    """

    def __init__(self, *, max_cached: int = 24, min_hits: int = 2) -> None:
        self.max_cached = int(max_cached)
        self.min_hits = int(min_hits)
        self.reset()

    def reset(self) -> None:
        self.cache: dict[tuple[int, int, int, float], tuple] = {}
        self.hits: dict[tuple[int, int, int, float], int] = {}
        self.pools: dict[int, object] = {}
        self.replays: int = 0
        self.captures: int = 0
        self.eager_calls: int = 0

    def stats(self) -> dict[str, int]:
        return {
            "cached_graphs": len(self.cache),
            "replays": self.replays,
            "captures": self.captures,
            "eager_calls": self.eager_calls,
        }

    def solve(
        self,
        kernel: torch.Tensor,
        quality: torch.Tensor,
        k: int,
        *,
        tau: float = 1e-10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(quality.shape[0])
        if k <= 0 or n == 0:
            return (
                torch.empty(0, device=kernel.device, dtype=torch.long),
                torch.zeros((), device=kernel.device, dtype=torch.long),
            )
        if k >= n:
            return (
                torch.arange(n, device=kernel.device, dtype=torch.long),
                torch.zeros((), device=kernel.device, dtype=torch.long),
            )
        if kernel.device.type != "cuda" or k <= 1:
            self.eager_calls += 1
            return solve_dpp_branchfree(kernel, quality, k, tau=tau)

        dev = kernel.device
        dev_idx = 0 if dev.index is None else int(dev.index)
        key = (dev_idx, n, int(k), float(tau))
        entry = self.cache.get(key)
        captured_now = False
        if entry is None:
            hits = self.hits.get(key, 0) + 1
            self.hits[key] = hits
            if hits < self.min_hits or len(self.cache) >= self.max_cached:
                self.eager_calls += 1
                return solve_dpp_branchfree(kernel, quality, k, tau=tau)

            with torch.cuda.device(dev):
                pool = self.pools.get(dev_idx)
                if pool is None:
                    pool = torch.cuda.graphs.graph_pool_handle()
                    self.pools[dev_idx] = pool

                st_kernel = torch.empty((n, n), dtype=torch.float32, device=dev)
                st_quality = torch.empty((n,), dtype=torch.float32, device=dev)
                st_kernel.copy_(kernel.float())
                st_quality.copy_(quality.float())

                side = torch.cuda.Stream(device=dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    _ = solve_dpp_branchfree(st_kernel, st_quality, k, tau=tau)
                torch.cuda.current_stream(dev).wait_stream(side)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=side):
                    st_sel, st_fb = solve_dpp_branchfree(st_kernel, st_quality, k, tau=tau)
                entry = (graph, st_kernel, st_quality, st_sel, st_fb)
                self.cache[key] = entry
                captured_now = True

        graph, st_kernel, st_quality, st_sel, st_fb = entry
        with torch.cuda.device(dev):
            st_kernel.copy_(kernel.float())
            st_quality.copy_(quality.float())
            graph.replay()
        if captured_now:
            self.captures += 1
        else:
            self.replays += 1
        return st_sel.clone(), st_fb.clone()


def _solve_dpp_greedy(kernel: torch.Tensor, quality: torch.Tensor, k: int, tau: float = 1e-10) -> tuple[torch.Tensor, int]:
    """Exact FP32 greedy MAP inference for Conditional DPP (Chen et al., NeurIPS 2018)."""
    selected, fb = solve_dpp_branchfree(kernel, quality, k, tau=tau)
    return selected, int(fb.item())


def _dpp_quality(scores: torch.Tensor, calibration: str, eps: float = 1e-6) -> torch.Tensor:
    cal = calibrate_scores(scores, mode=calibration).float()
    is_zero_const = ((cal.max() - cal.min()) < 1e-12) & (cal.max() < eps)
    return torch.where(is_zero_const, torch.full_like(cal, 0.5), cal.clamp_min(eps))


def _source_minmax(scores: torch.Tensor, *, dpp_eps: float | None = None) -> torch.Tensor:
    """Match the two denominator safeguards used in the FastV/HAWK comparison."""
    s = scores.float()
    if not torch.isfinite(s).all():
        raise ValueError("Input relevance scores must be finite.")
    lo = s.min()
    span = s.max() - lo
    if dpp_eps is None:
        return (s - lo) / span.clamp_min(1e-8)
    raw = (s - lo) / span.clamp_min(1e-12)
    return torch.where(span < 1e-12, torch.full_like(s, 0.5), raw.clamp_min(dpp_eps))


def select_dpp(
    features: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    *,
    calibration: str = "midrank",
    eps: float = 1e-6,
    tau: float = 1e-10,
    solver: CUDAGraphDPPSolver | None = None,
    return_tensor_fallbacks: bool = False,
    selection_order: bool = False,
    source_minmax: bool = False,
) -> tuple[torch.Tensor, int | torch.Tensor]:
    """Use the eager solver for ordered traces, as the graph returns sorted sets."""
    n = scores.numel()
    device = scores.device
    if k <= 0 or n == 0:
        zero_fb = torch.zeros((), device=device, dtype=torch.long) if return_tensor_fallbacks else 0
        return torch.empty(0, device=device, dtype=torch.long), zero_fb
    if k >= n and not selection_order:
        zero_fb = torch.zeros((), device=device, dtype=torch.long) if return_tensor_fallbacks else 0
        return torch.arange(n, device=device, dtype=torch.long), zero_fb

    feats = F.normalize(features.float(), dim=-1)
    quality = (_source_minmax(scores, dpp_eps=eps) if source_minmax and calibration == "minmax"
               else _dpp_quality(scores, calibration, eps))
    weighted = feats * quality[:, None]
    kernel = weighted @ weighted.T
    selected, fb_t = (
        solver.solve(kernel, quality, k, tau=tau)
        if solver is not None and not selection_order
        else solve_dpp_branchfree(kernel, quality, k, tau=tau, selection_order=selection_order)
    )
    return selected, (fb_t if return_tensor_fallbacks else int(fb_t.item()))


def select_mmr(
    features: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    *,
    alpha: float = 0.50,
    calibration: str = "midrank",
    streaming: bool = False,
    selection_order: bool = False,
    source_minmax: bool = False,
):
    """Convex Maximal Marginal Relevance (MMR): argmax_i [(1 - alpha) r_i - alpha max_{j in A} G_ij]."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    n = scores.numel()
    device = scores.device
    if k <= 0 or n == 0:
        out = torch.empty(0, device=device, dtype=torch.long)
        return out
    if k >= n:
        if not selection_order:
            return torch.arange(n, device=device, dtype=torch.long)
        k = n

    rel = (_source_minmax(scores) if source_minmax and calibration == "minmax"
           else calibrate_scores(scores, mode=calibration).float())
    if alpha == 0.0:
        if selection_order:
            return rel.argsort(descending=True, stable=True)[:k]
        return select_topk(rel, k)

    feats = F.normalize(features.float(), dim=-1)
    gram = None if streaming else (feats @ feats.T)

    chosen = torch.zeros(n, device=device, dtype=torch.bool)
    first = rel.argmax().view(1)
    chosen.scatter_(0, first, True)
    selected = [first]
    max_sim = (feats @ feats.index_select(0, first).squeeze(0)) if streaming else gram.index_select(0, first)[0].clone()

    # Match the weight sweep's arithmetic by dividing the objective by 1-alpha.
    penalty = alpha / (1.0 - alpha) if alpha < 1.0 else None
    for t in range(1, k):
        obj = rel - penalty * max_sim if penalty is not None else -max_sim
        idx = obj.masked_fill(chosen, -torch.inf).argmax().view(1)
        chosen.scatter_(0, idx, True)
        selected.append(idx)
        if t + 1 < k:
            sim_col = (feats @ feats.index_select(0, idx).squeeze(0)) if streaming else gram.index_select(0, idx)[0]
            max_sim = torch.maximum(max_sim, sim_col)

    out = torch.cat(selected)
    if not selection_order:
        out = out.sort().values
    return out


def select_divprune(features: torch.Tensor, k: int) -> torch.Tensor:
    """DivPrune (CVPR 2025): Max-Min cosine distance greedy selection."""
    n = features.shape[0]
    device = features.device
    if k <= 0 or n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=device, dtype=torch.long)

    feats = F.normalize(features.float(), dim=-1)
    dist = 1.0 - (feats @ feats.T)
    chosen = torch.zeros(n, dtype=torch.bool, device=device)
    first = (
        dist.topk(2, dim=0, largest=False).values[1].argmax().view(1)
        if n >= 2
        else torch.zeros(1, dtype=torch.long, device=device)
    )
    chosen.scatter_(0, first, True)
    min_dist = dist.index_select(0, first)[0]
    selected = [first]
    for _ in range(1, k):
        idx = min_dist.masked_fill(chosen, -torch.inf).argmax().view(1)
        chosen.scatter_(0, idx, True)
        min_dist = torch.minimum(min_dist, dist.index_select(0, idx)[0])
        selected.append(idx)
    return torch.cat(selected).sort().values


def select_cdpruner_l0(
    visual_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    k: int,
    *,
    eps: float = 1e-6,
    pre_eps_norm: bool = False,
    solver: CUDAGraphDPPSolver | None = None,
    return_tensor_fallbacks: bool = False,
) -> tuple[torch.Tensor, int | torch.Tensor]:
    """CDPruner (NeurIPS 2025) Layer-0 projected visual-query cosine Conditional DPP."""
    n = visual_embeddings.shape[0]
    device = visual_embeddings.device
    if k <= 0 or n == 0:
        zero_fb = torch.zeros((), device=device, dtype=torch.long) if return_tensor_fallbacks else 0
        return torch.empty(0, device=device, dtype=torch.long), zero_fb
    if k >= n:
        zero_fb = torch.zeros((), device=device, dtype=torch.long) if return_tensor_fallbacks else 0
        return torch.arange(n, device=device, dtype=torch.long), zero_fb

    feats = F.normalize(visual_embeddings.float(), dim=-1)
    q_mean = F.normalize(query_embeddings.float().mean(0), dim=0)
    rel = feats @ q_mean
    if pre_eps_norm:
        lo, hi = rel.min(), rel.max()
        quality = ((rel - lo) + eps) / (hi - lo).clamp_min(1e-8)
        weighted = feats * quality[:, None]
        kernel = weighted @ weighted.T
        selected, fb_t = (
            solver.solve(kernel, quality, k)
            if solver is not None
            else solve_dpp_branchfree(kernel, quality, k)
        )
        return selected, (fb_t if return_tensor_fallbacks else int(fb_t.item()))
    return select_dpp(
        feats,
        rel,
        k,
        calibration="minmax",
        eps=eps,
        solver=solver,
        return_tensor_fallbacks=return_tensor_fallbacks,
    )


def select_dart(
    normed_hidden: torch.Tensor,
    key_states: torch.Tensor,
    vis_cols: torch.Tensor,
    text_start: int,
    k: int,
    *,
    pivot_image: int = 4,
    pivot_text: int = 4,
) -> torch.Tensor:
    """DART (EMNLP 2025): Layer-1 key L1-norm image/text pivots + cosine anti-duplication."""
    n = vis_cols.numel()
    device = normed_hidden.device
    if k <= 0 or n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=device, dtype=torch.long)

    key_flat = key_states.permute(0, 2, 1, 3).reshape(1, key_states.shape[2], -1)[0].float()
    vis_keys = key_flat.index_select(0, vis_cols)
    n_img_piv = min(pivot_image, k)
    img_local_pivs = vis_keys.norm(p=1, dim=-1).topk(n_img_piv).indices.tolist()
    vis_cols_list = vis_cols.tolist()
    img_global_pivs = [vis_cols_list[idx] for idx in img_local_pivs]

    seq_len = key_flat.shape[0]
    if text_start < seq_len:
        txt_keys = key_flat[text_start:]
        n_txt_piv = min(pivot_text, txt_keys.shape[0])
        txt_global_pivs = (
            (txt_keys.norm(p=1, dim=-1).topk(n_txt_piv).indices + text_start).tolist()
            if n_txt_piv > 0
            else []
        )
    else:
        txt_global_pivs = []

    selected = list(img_local_pivs)
    rem_needed = k - n_img_piv
    if rem_needed <= 0:
        return torch.tensor(selected, device=device, dtype=torch.long).sort().values

    pivots = sorted(set(img_global_pivs + txt_global_pivs))
    feats = F.normalize(normed_hidden[0].float(), dim=-1)
    vis_feats = feats.index_select(0, vis_cols)
    available = torch.ones(n, dtype=torch.bool, device=device)
    available[torch.tensor(selected, device=device, dtype=torch.long)] = False

    base, extra = divmod(rem_needed, len(pivots))
    for p_idx, piv in enumerate(pivots):
        quota = base + (1 if p_idx < extra else 0)
        if quota <= 0:
            continue
        neg_cos = (-(vis_feats @ feats[piv])).masked_fill(~available, -torch.inf)
        picked = neg_cos.topk(quota).indices
        available[picked] = False
        selected.extend(picked.tolist())

    return torch.tensor(selected, device=device, dtype=torch.long).sort().values


def select_agilepruner(
    visual_hidden: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    *,
    erank_avg: float = 90.0,
    tau_max: float = 0.25,
) -> torch.Tensor:
    """AgilePruner (ICLR 2026): effective-rank adaptive attention-distance thresholding."""
    n = scores.numel()
    device = scores.device
    if k <= 0 or n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=device, dtype=torch.long)

    x = visual_hidden.float()
    if x.shape[0] <= 1:
        erank_input = 1.0
    else:
        x = x - x.mean(dim=0, keepdim=True)
        eigvals = torch.linalg.eigvalsh(torch.mm(x, x.T))
        s = torch.sqrt(torch.clamp(eigvals, min=1e-12))
        p = s / (s.sum() + 1e-12)
        erank_input = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())

    feats = F.normalize(visual_hidden.float(), dim=-1)
    dist = 1.0 - (feats @ feats.T)
    sorted_indices = torch.argsort(scores.float(), descending=True, stable=True)
    rank_of = torch.empty(n, dtype=torch.long, device=device)
    rank_of[sorted_indices] = torch.arange(1, n + 1, device=device)

    alive = torch.ones(n, dtype=torch.bool, device=device)
    selected = []
    sorted_list = sorted_indices.tolist()
    rank_list = rank_of.tolist()

    for i in sorted_list:
        if not alive[i]:
            continue
        if len(selected) >= k:
            break
        selected.append(i)
        alive[i] = False
        tau_i = min(float(rank_list[i]) * (erank_input / float(erank_avg) * 0.01), float(tau_max))
        alive[(dist[i] < tau_i) & alive] = False

    if len(selected) < k:
        selected_set = set(selected)
        for i in sorted_list:
            if len(selected) >= k:
                break
            if i not in selected_set:
                selected.append(i)
                selected_set.add(i)

    return torch.tensor(selected, device=device, dtype=torch.long).sort().values


def select_scope(
    features: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    *,
    alpha: float = 1.0,
    calibration: str = "minmax",
    tensor_index: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """SCOPE greedy saliency-coverage selection (Deng et al., NeurIPS 2025, Algorithm 1).

    Maximizes Delta_cov(v; S) * q_v^alpha with Delta_cov(v; S) = sum_u [max(G_{uv}, c_u) - c_u].
    """
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}.")
    n = scores.numel()
    device = scores.device
    if k <= 0 or n == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=device, dtype=torch.long)

    s = scores.float()
    if not bool(torch.isfinite(s).all().item()):
        raise ValueError("Input relevance scores must be finite (no NaN or Inf).")
    q = calibrate_scores(s, mode=calibration).float().clamp_min(eps)
    if float(alpha) != 1.0:
        q = q.pow(float(alpha))

    fn = F.normalize(features.float(), dim=-1)
    sim = fn @ fn.T
    cov = torch.zeros(n, device=device, dtype=torch.float32)
    avail = torch.ones(n, device=device, dtype=torch.bool)
    picked: list[int] = []
    indices = torch.empty(k, device=device, dtype=torch.long) if tensor_index else None
    for step in range(k):
        gain = (sim - cov.unsqueeze(1)).clamp_min(0.0).sum(dim=0)
        cand = (gain * q).masked_fill(~avail, -float("inf"))
        if indices is not None:
            winner = cand.argmax().view(1)
            indices[step] = winner[0]
            avail.scatter_(0, winner, False)
            cov = torch.maximum(cov, sim.index_select(1, winner).squeeze(1))
            continue
        best = int(cand.argmax().item())
        picked.append(best)
        avail[best] = False
        cov = torch.maximum(cov, sim[:, best])
    if indices is not None:
        return indices.sort().values
    return torch.tensor(picked, device=device, dtype=torch.long).sort().values
