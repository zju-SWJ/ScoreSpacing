"""Score calibration maps and distribution diagnostics for visual token pruning."""

from __future__ import annotations

import math
import torch

PARAMETER_FREE_CALIBRATIONS = ("minmax", "midrank")
PARAMETERIZED_CALIBRATIONS = {"rank_power": ("p", 1.0)}
CALIBRATION_MODES = ("minmax", "midrank", "rank_power:0.5", "rank_power:2.0")


def parse_calibration_spec(
    mode: str, *, param: float | None = None, p: float | None = None,
) -> tuple[str, float | None]:
    """Parse Min–Max, Midrank, or a positive power of the normalized midrank."""
    name, sep, value = mode.strip().partition(":")
    if name in PARAMETER_FREE_CALIBRATIONS and not sep and param is None and p is None:
        return name, None
    if name != "rank_power":
        raise ValueError(f"Expected minmax, midrank or rank_power:<exponent>, got {mode!r}")
    supplied = [x for x in (value if sep else None, param, p) if x is not None]
    if len(supplied) > 1:
        raise ValueError("Specify the exponent only once")
    exponent = float(supplied[0]) if supplied else 1.0
    if not math.isfinite(exponent) or exponent <= 0:
        raise ValueError("The exponent must be finite and positive")
    return name, exponent


def canonical_calibration_name(mode: str) -> str:
    """Return a canonical string representation of a calibration spec (validating syntax & bounds)."""
    family, val = parse_calibration_spec(mode)
    if val is None:
        return family
    return f"{family}:{repr(val)}"


def _as_float(scores: torch.Tensor) -> torch.Tensor:
    """Preserve float64 precision when supplied; otherwise cast to float32."""
    return scores if scores.dtype == torch.float64 else scores.float()


def _validate_finite(scores: torch.Tensor) -> torch.Tensor:
    s = _as_float(scores)
    if s.numel() > 0 and not bool(torch.isfinite(s).all().item()):
        raise ValueError("Input relevance scores must be finite (no NaN or Inf).")
    return s


def _minmax01_checked(s: torch.Tensor) -> torch.Tensor:
    if s.numel() == 0:
        return s.clone()
    lo, hi = s.min(), s.max()
    span = hi - lo
    tol = 0.0 if s.dtype == torch.float64 else 1e-12
    degenerate = span <= tol
    safe_span = torch.where(degenerate, torch.ones_like(span), span)
    scaled = ((s - lo) / safe_span).clamp(0.0, 1.0)
    return torch.where(degenerate, torch.zeros_like(s), scaled)


def minmax01(scores: torch.Tensor) -> torch.Tensor:
    """Linear Min-Max scaling into [0, 1] (defined as 0 when max == min, Eq. 1)."""
    return _minmax01_checked(_validate_finite(scores))


def _midrank_1based_checked(s: torch.Tensor) -> torch.Tensor:
    """Exact 1-based tie-averaged midranks in [1, N] on an already-validated float tensor."""
    n = s.numel()
    if n == 0:
        return s.clone()
    if n <= 1:
        return torch.ones_like(s)
    order = torch.argsort(s, stable=True)
    sorted_s = s.index_select(0, order)
    lt = torch.searchsorted(sorted_s, s, right=False).to(s.dtype)
    le = torch.searchsorted(sorted_s, s, right=True).to(s.dtype)
    return 0.5 * (1.0 + lt + le)


def _midrank_1based(scores: torch.Tensor) -> torch.Tensor:
    return _midrank_1based_checked(_validate_finite(scores))


def _midrank01_checked(s: torch.Tensor) -> torch.Tensor:
    n = s.numel()
    if n == 0:
        return s.clone()
    if n <= 1:
        return torch.zeros_like(s)
    return (_midrank_1based_checked(s) - 1.0) / float(n - 1)


def midrank01(scores: torch.Tensor) -> torch.Tensor:
    """Normalized midranks u_i = (midrank(a_i) - 1) / (N - 1) in [0, 1].

    - Distinct scores yield the grid 0, 1/(N-1), ..., 1.
    - Constant vector (N >= 2) -> all 0.5.
    - Singleton (N == 1) -> 0.0.
    """
    return _midrank01_checked(_validate_finite(scores))


def calibrate_scores(
    scores: torch.Tensor, mode: str = "midrank", *,
    param: float | None = None, p: float | None = None,
) -> torch.Tensor:
    """Apply a score map without changing the feature tensor or token order."""
    family, exponent = parse_calibration_spec(mode, param=param, p=p)
    if family == "minmax":
        return minmax01(scores)
    ranks = midrank01(scores)
    return ranks if exponent is None else ranks.pow(exponent)


def fit_power_law(scores: torch.Tensor) -> dict[str, float]:
    """Fit log attention against log rank on all tokens of one input (Table 1)."""
    if scores.ndim != 1 or not scores.numel():
        raise ValueError("Expected a nonempty vector of raw attention scores")
    s = _validate_finite(scores.float()).sort(descending=True).values
    if s[-1] < 0:
        raise ValueError("Attention scores must be nonnegative")
    if s.numel() < 4 or s[0] == s[-1]:
        return {"beta": 0.0, "r2": 0.0}
    y = s.clamp_min(max(float(s[0]) * 1e-12, 1e-20)).log()
    x = torch.arange(1, s.numel() + 1, device=s.device, dtype=torch.float32).log()
    x = x - x.mean()
    centered = y - y.mean()
    total = float(centered.square().sum())
    if total < 1e-12:
        return {"beta": 0.0, "r2": 0.0}
    beta = -float((x * centered).sum()) / float(x.square().sum())
    residual = float((y - (y.mean() - beta * x)).square().sum())
    return {"beta": beta, "r2": max(0.0, min(1.0, 1.0 - residual / total))}
