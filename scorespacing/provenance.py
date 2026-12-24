"""Hardware and software provenance helpers for cross-GPU fairness enforcement.

Records privacy-clean hardware/stack metadata (GPU model, SM capability, VRAM,
CUDA/cuDNN/PyTorch/Transformers versions, dtype, attention backend) and fails
fast when checkpoints or same-table result sets mix incompatible GPU
architectures unless explicitly overridden after a verified parity check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def code_sha256(entrypoint: str) -> str:
    """Fingerprint the evaluation script and package sources without machine paths."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in [Path(entrypoint), *sorted(root.rglob("*.py"))]:
        name = path.name if path == Path(entrypoint) else path.relative_to(root).as_posix()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


# Keys that affect BF16/FP16 numerical kernels and must match across runs in
# the same comparison table or resumed checkpoint.
NUMERIC_PROVENANCE_KEYS: tuple[str, ...] = (
    "device_type",
    "gpu_name",
    "gpu_arch_sm",
    "cuda_version",
    "torch_version",
    "transformers_version",
    "dtype",
    "attn_impl",
)


def _format_dtype(dtype: Any) -> str | None:
    if dtype is None:
        return None
    return str(dtype)


def _resolve_cuda_index(device: str | torch.device | None) -> int:
    if isinstance(device, torch.device) and device.index is not None:
        return int(device.index)
    if isinstance(device, str) and ":" in device:
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            pass
    return int(torch.cuda.current_device())


def resolve_model_attn_impl(model: Any) -> str | None:
    """Resolve active decoder attention backend across single and composite MLLM wrappers (e.g. InternVL)."""
    candidates = (
        getattr(getattr(model, "language_model", None), "config", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "config", None),
        getattr(getattr(model, "model", None), "config", None),
        getattr(model, "config", None),
    )
    for cfg in candidates:
        if cfg is None:
            continue
        val = getattr(cfg, "_attn_implementation", None)
        if val:
            return str(val)
    return None


def collect_hardware_provenance(
    device: str | torch.device | None = "cuda",
    *,
    dtype: Any = None,
    attn_impl: str | None = None,
) -> dict[str, Any]:
    """Collect privacy-clean hardware & software provenance (no hostnames/usernames/paths)."""
    try:
        import transformers

        tf_version: str | None = str(getattr(transformers, "__version__", None))
    except Exception:
        tf_version = None

    wants_cuda = (
        (isinstance(device, torch.device) and device.type == "cuda")
        or (isinstance(device, str) and device.startswith("cuda"))
        or (device is None)
    )
    use_cuda = bool(wants_cuda and torch.cuda.is_available())

    gpu_name: str | None = None
    gpu_arch_sm: str | None = None
    gpu_vram_mb: int | None = None
    cuda_version: str | None = None
    cudnn_version: int | None = None

    if use_cuda:
        idx = _resolve_cuda_index(device)
        props = torch.cuda.get_device_properties(idx)
        gpu_name = str(props.name)
        major, minor = torch.cuda.get_device_capability(idx)
        gpu_arch_sm = f"sm_{major}{minor}"
        gpu_vram_mb = int(round(props.total_memory / (1024 * 1024)))
        cuda_version = str(torch.version.cuda) if torch.version.cuda is not None else None
        cudnn_ver = torch.backends.cudnn.version()
        cudnn_version = int(cudnn_ver) if cudnn_ver is not None else None

    return {
        "device_type": "cuda" if use_cuda else "cpu",
        "gpu_name": gpu_name,
        "gpu_arch_sm": gpu_arch_sm,
        "gpu_vram_mb": gpu_vram_mb,
        "cuda_version": cuda_version,
        "cudnn_version": cudnn_version,
        "torch_version": str(torch.__version__),
        "transformers_version": tf_version,
        "dtype": _format_dtype(dtype),
        "attn_impl": str(attn_impl) if attn_impl is not None else None,
    }


def _extract_hardware_from_payload(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Extract normalized hardware dict and mixed-GPU flag from modern or legacy JSON/JSONL headers."""
    if not isinstance(payload, dict):
        return None, False
    fp = payload.get("_fingerprint") if isinstance(payload.get("_fingerprint"), dict) else None
    cfg = payload.get("config") if isinstance(payload.get("config"), dict) else None
    sources = [s for s in (payload, fp, cfg) if isinstance(s, dict)]

    is_mixed = any(
        bool(s.get("cross_gpu_override")) or (isinstance(s.get("hardware_history"), list) and len(s["hardware_history"]) > 1)
        for s in sources
    )
    for s in sources:
        hw = s.get("hardware")
        if isinstance(hw, dict):
            return hw, is_mixed

    # Fallback for legacy eval_bench / eval_cross_backbone files storing config.protocol.gpu
    proto = cfg.get("protocol") if isinstance(cfg, dict) and isinstance(cfg.get("protocol"), dict) else None
    if isinstance(proto, dict) and proto.get("gpu"):
        return {
            "device_type": "cuda",
            "gpu_name": str(proto["gpu"]),
            "gpu_arch_sm": proto.get("gpu_arch_sm"),
            "cuda_version": proto.get("cuda"),
            "torch_version": proto.get("torch"),
            "transformers_version": proto.get("transformers"),
            "dtype": proto.get("dtype"),
            "attn_impl": proto.get("attention"),
        }, is_mixed
    return None, is_mixed


def check_hardware_compatibility(
    expected_hw: dict[str, Any] | None,
    actual_hw: dict[str, Any] | None,
    *,
    strict_vram: bool = False,
) -> list[str]:
    """Return human-readable provenance mismatches between two hardware dicts."""
    if not expected_hw and not actual_hw:
        return []
    if not expected_hw or not actual_hw:
        return [
            f"missing hardware provenance (expected_present={bool(expected_hw)}, actual_present={bool(actual_hw)})"
        ]

    mismatches: list[str] = []
    keys = list(NUMERIC_PROVENANCE_KEYS)
    if strict_vram:
        keys.append("gpu_vram_mb")

    for key in keys:
        ev = expected_hw.get(key)
        av = actual_hw.get(key)
        # Legacy protocol fallbacks may omit gpu_arch_sm/cuda_version/dtype/attn_impl on one side;
        # only skip optional None pairs when comparing against a partial legacy record.
        if key in ("dtype", "attn_impl", "gpu_arch_sm", "cuda_version") and (ev is None or av is None):
            continue
        if ev != av:
            mismatches.append(f"{key}: expected={ev!r}, actual={av!r}")
    return mismatches


def assert_same_hardware_provenance(
    expected_hw: dict[str, Any] | None,
    actual_hw: dict[str, Any] | None,
    *,
    allow_cross_gpu: bool = False,
    strict_vram: bool = False,
    context: str = "",
) -> list[str]:
    """Fail fast on GPU/stack mismatch unless allow_cross_gpu=True is explicitly passed."""
    mismatches = check_hardware_compatibility(expected_hw, actual_hw, strict_vram=strict_vram)
    if not mismatches:
        return []

    prefix = f"[{context}] " if context else ""
    detail = "; ".join(mismatches)
    if allow_cross_gpu:
        print(
            f"[WARN][CROSS-GPU-OVERRIDE] {prefix}Hardware/stack mismatch explicitly allowed: {detail}",
            flush=True,
        )
        return mismatches

    raise RuntimeError(
        f"{prefix}Hardware/stack provenance mismatch detected ({detail}). "
        "To preserve single-GPU numerical fairness, run on the matching GPU architecture/stack "
        "or pass --allow-cross-gpu only after a verified parity check."
    )


def record_hardware_override(
    target_cfg: dict[str, Any],
    existing_cfg: dict[str, Any] | None,
    current_hw: dict[str, Any] | None,
    mismatches: list[str],
    *,
    allow_cross_gpu: bool = False,
    context: str = "",
) -> bool:
    """Propagate and persist mixed-GPU override metadata so audits cannot be laundered.

    Returns True if target_cfg now carries mixed-GPU history (`cross_gpu_override=True`).
    """
    ex = existing_cfg if isinstance(existing_cfg, dict) else {}
    prev_mixed = bool(ex.get("cross_gpu_override")) or (
        isinstance(ex.get("hardware_history"), list) and len(ex["hardware_history"]) > 1
    )
    if prev_mixed and not allow_cross_gpu:
        prefix = f"[{context}] " if context else ""
        raise RuntimeError(
            f"{prefix}Existing artifact already contains mixed-GPU history (cross_gpu_override). "
            "Use a fresh output directory or pass --allow-cross-gpu."
        )
    if not prev_mixed and not mismatches:
        return False

    hist: list[Any] = []
    for src in (ex.get("hardware_history"), target_cfg.get("hardware_history")):
        if isinstance(src, list):
            for item in src:
                if item and item not in hist:
                    hist.append(item)
    for hw_item in (ex.get("hardware"), target_cfg.get("hardware"), current_hw):
        if isinstance(hw_item, dict) and hw_item not in hist:
            hist.append(hw_item)
    target_cfg["cross_gpu_override"] = True
    if hist:
        target_cfg["hardware_history"] = hist
    return True


def check_directory_hardware_consistency(
    output_dir: Path,
    current_hw: dict[str, Any],
    *,
    glob_pattern: str = "*.json",
    allow_cross_gpu: bool = False,
    strict_missing: bool = False,
    ignore_substrings: tuple[str, ...] = ("summary", "bootstrap"),
) -> list[str]:
    """Verify that sibling result JSON/JSONL files in output_dir share the same hardware provenance."""
    if not output_dir.exists():
        return []

    recorded_overrides: list[str] = []
    for path in sorted(output_dir.glob(glob_pattern)):
        if any(tok in path.name for tok in ignore_substrings):
            continue
        try:
            if path.suffix == ".jsonl":
                with path.open("r", encoding="utf-8") as f:
                    payload = json.loads(f.readline())
            else:
                payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        other_hw, is_mixed = _extract_hardware_from_payload(payload)
        if is_mixed:
            if not allow_cross_gpu:
                raise RuntimeError(
                    f"[sibling {path.name}] File already contains mixed-GPU history (cross_gpu_override). "
                    "Use a fresh output directory or pass --allow-cross-gpu."
                )
            recorded_overrides.append(f"{path.name}: existing mixed-GPU history (cross_gpu_override)")
        if other_hw is None:
            msg = f"[sibling {path.name}] Missing embedded hardware provenance in existing result file."
            if strict_missing and not allow_cross_gpu:
                raise RuntimeError(f"{msg} Use a fresh output directory or pass --allow-cross-gpu.")
            print(f"[WARN][MISSING-HW-PROVENANCE] {msg}", flush=True)
            continue
        mismatches = assert_same_hardware_provenance(
            other_hw,
            current_hw,
            allow_cross_gpu=allow_cross_gpu,
            context=f"sibling {path.name}",
        )
        if mismatches:
            recorded_overrides.append(f"{path.name}: {'; '.join(mismatches)}")
    return recorded_overrides
