"""Track 5: Pure PyTorch reference implementations for fused option/span readout.

These functions are the portable numerical oracle for the Triton kernels in
``triton_kernel.py``. They run on CPU or CUDA in ``fp32``/``bf16``/``fp16``
and execute every reduction (RMSNorm, dot-products, temperature division,
safe-softmax) in ``float32`` regardless of the input dtype, matching the
``d3`` readout precision contract (docs/D3_VLLM_BASELINE.md §2.2).

CUDA Graph discipline: no ``.item()`` / ``.any()`` host synchronizations are
executed on CUDA tensors in the hot path.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor

__all__ = [
    "reference_rmsnorm",
    "reference_fused_option_readout",
    "reference_span_pool_readout",
    "full_vocab_readout_baseline",
    "resolve_temperatures",
    "masked_temperature_softmax",
]

_NEG_INF = float("-inf")


def reference_rmsnorm(
    x: Tensor,
    weight: Tensor | None,
    eps: float = 1e-6,
    add_unit_offset: bool = False,
) -> Tensor:
    """RMSNorm over the last dimension computed in fp32 (or identity cast if ``weight is None``)."""
    x32 = x.float()
    if weight is None:
        return x32
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    y = x32 * torch.rsqrt(var + eps)
    w = weight.float()
    if add_unit_offset:
        w = 1.0 + w
    return y * w


def resolve_temperatures(
    temperatures: Tensor | float | int | None,
    n_readout: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Normalize temperature inputs to a strictly-positive fp32 ``[N]`` tensor without GPU-CPU sync."""
    if temperatures is None:
        return torch.ones(n_readout, device=device, dtype=dtype)
    if isinstance(temperatures, (int, float)):
        t = float(temperatures)
        if not (t > 0.0 and math.isfinite(t)):
            raise ValueError(f"Temperature must be finite and positive, got {t!r}.")
        return torch.full((n_readout,), t, device=device, dtype=dtype)
    if isinstance(temperatures, Tensor):
        if not temperatures.is_cuda:
            if bool((temperatures <= 0.0).any()) or not bool(torch.isfinite(temperatures).all()):
                raise ValueError("All temperatures must be finite and strictly positive.")
        temps = temperatures.to(device=device, dtype=dtype).reshape(-1)
        if temps.numel() == 1 and n_readout != 1:
            return temps.expand(n_readout).contiguous()
        if temps.numel() != n_readout:
            raise ValueError(
                f"temperatures has {temps.numel()} entries, expected {n_readout}."
            )
        return temps.contiguous()
    raise TypeError(f"Unsupported temperatures type: {type(temperatures)!r}")


def masked_temperature_softmax(
    raw_logits: Tensor, temperatures: Tensor, valid: Tensor
) -> Tensor:
    """Max-subtracted fp32 softmax over ``z_c / T_n`` with invalid slots forced to 0."""
    scaled = raw_logits / temperatures.reshape(-1, 1)
    scaled = torch.where(valid, scaled, torch.full_like(scaled, _NEG_INF))
    row_max = scaled.max(dim=-1).values
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    exp = torch.exp(scaled - row_max.reshape(-1, 1))
    exp = torch.where(valid, exp, torch.zeros_like(exp))
    denom = exp.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return exp / denom


def reference_fused_option_readout(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Reference oracle for the fused option-code readout."""
    if hidden_states.dim() != 2:
        raise ValueError(f"hidden_states must be [N, D], got {tuple(hidden_states.shape)}.")
    if option_token_ids.dim() != 2:
        raise ValueError(
            f"option_token_ids must be [N, C_max], got {tuple(option_token_ids.shape)}."
        )
    n_readout, dim = hidden_states.shape
    if option_token_ids.shape[0] != n_readout:
        raise ValueError(
            f"option_token_ids rows ({option_token_ids.shape[0]}) != hidden rows ({n_readout})."
        )
    if vocab_weight.dim() != 2 or vocab_weight.shape[1] != dim:
        raise ValueError(
            f"vocab_weight must be [Rows, {dim}], got {tuple(vocab_weight.shape)}."
        )
    if norm_weight is not None and norm_weight.numel() != dim:
        raise ValueError(f"norm_weight must have {dim} elements.")

    device = hidden_states.device
    n_rows = vocab_weight.shape[0]
    ids = option_token_ids.to(device=device, dtype=torch.long)
    if not ids.is_cuda and ids.numel() > 0:
        max_id = int(ids.max().item())
        if max_id >= n_rows:
            raise ValueError(
                f"option token id {max_id} out of range for vocab_weight rows {n_rows}."
            )
    valid = (ids >= 0) & (ids < n_rows)
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))

    temps = resolve_temperatures(temperatures, n_readout, device)
    x_norm = reference_rmsnorm(
        hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset
    )
    n_opts = ids.shape[1]
    rows = vocab_weight.float()[safe_ids.reshape(-1)].view(n_readout, n_opts, dim)
    logits = torch.einsum("ncd,nd->nc", rows, x_norm)
    logits = torch.where(valid, logits, torch.full_like(logits, _NEG_INF))
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits


def full_vocab_readout_baseline(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Naive full-vocab ``[N, V]`` RMSNorm + MatMul + gather + softmax baseline."""
    device = hidden_states.device
    n_readout = hidden_states.shape[0]
    n_rows = vocab_weight.shape[0]
    ids = option_token_ids.to(device=device, dtype=torch.long)
    valid = (ids >= 0) & (ids < n_rows)
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    temps = resolve_temperatures(temperatures, n_readout, device)

    x_norm = reference_rmsnorm(
        hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset
    )
    full_logits = x_norm @ vocab_weight.float().t()
    logits = torch.gather(full_logits, 1, safe_ids)
    logits = torch.where(valid, logits, torch.full_like(logits, _NEG_INF))
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits


def reference_span_pool_readout(
    hidden_states: Tensor,
    span_bounds: Tensor,
    span_row_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    pooling: str = "mean",
) -> Tuple[Tensor, Tensor]:
    """Reference oracle for ``OPTION_SPAN`` pooled readout."""
    if pooling not in ("mean", "sum"):
        raise ValueError(f"pooling must be 'mean' or 'sum', got {pooling!r}.")
    if hidden_states.dim() != 2:
        raise ValueError(f"hidden_states must be [T, D], got {tuple(hidden_states.shape)}.")
    if span_bounds.dim() != 3 or span_bounds.shape[-1] != 2:
        raise ValueError(f"span_bounds must be [N, C, 2], got {tuple(span_bounds.shape)}.")
    total, dim = hidden_states.shape
    n_readout, n_opts = span_bounds.shape[0], span_bounds.shape[1]
    device = hidden_states.device
    bounds_cpu = span_bounds.detach().cpu().to(torch.long)
    row_ids_cpu = span_row_ids.detach().cpu().to(torch.long)
    valid_cpu = (bounds_cpu[..., 0] >= 0) & (bounds_cpu[..., 1] > bounds_cpu[..., 0])
    if bool(((row_ids_cpu[valid_cpu] >= vocab_weight.shape[0]) | (row_ids_cpu[valid_cpu] < 0)).any()):
        raise ValueError("span_row_ids contain out-of-range rows on valid spans.")
    if bool((bounds_cpu[..., 0][valid_cpu] < 0).any()) or bool(
        (bounds_cpu[..., 1][valid_cpu] > total).any()
    ):
        raise ValueError("span bounds exceed hidden_states length.")

    x_norm = reference_rmsnorm(
        hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset
    )
    logits = torch.full((n_readout, n_opts), _NEG_INF, device=device, dtype=torch.float32)
    w32 = vocab_weight.float()
    for n in range(n_readout):
        for c in range(n_opts):
            if not bool(valid_cpu[n, c]):
                continue
            start = int(bounds_cpu[n, c, 0].item())
            end = int(bounds_cpu[n, c, 1].item())
            pooled = x_norm[start:end]
            pooled = pooled.mean(dim=0) if pooling == "mean" else pooled.sum(dim=0)
            row = w32[int(row_ids_cpu[n, c].item())]
            logits[n, c] = torch.dot(pooled.reshape(-1), row.reshape(-1))

    valid = valid_cpu.to(device=device)
    temps = resolve_temperatures(temperatures, n_readout, device)
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits
