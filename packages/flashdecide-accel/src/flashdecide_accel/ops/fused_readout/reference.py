"""Track 5: Pure PyTorch reference implementations for fused option/span readout.

These functions are the portable numerical oracle for the Triton kernels in
``triton_kernel.py``. They run on CPU or CUDA in ``fp32``/``bf16``/``fp16``
and execute every reduction (RMSNorm, dot-products, temperature division,
safe-softmax) in ``float32`` regardless of the input dtype, matching the
``d3`` readout precision contract (docs/D3_VLLM_BASELINE.md §2.2).

Returned tuples are always ``(probs, raw_logits)`` where:

- ``raw_logits[n, c]`` is the PRE-temperature dot-product logit ``z_c``
  (``-inf`` on ``-1`` padded slots) so downstream temperature recalibration
  never double-applies a temperature;
- ``probs[n, c] = softmax(z_c / T_n)`` computed with a max-subtracted
  (safe) fp32 softmax, exactly ``0.0`` on padded slots.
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
    weight: Tensor,
    eps: float = 1e-6,
    add_unit_offset: bool = False,
) -> Tensor:
    """RMSNorm over the last dimension computed in fp32.

    ``add_unit_offset=True`` reproduces the zero-centered ``Qwen3_5`` / ``d3``
    parameterization ``y = rms(x) * (1 + w)``; ``False`` reproduces the
    standard ``Qwen2`` / ``Llama`` form ``y = rms(x) * w``.
    """
    x32 = x.float()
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
    """Normalize temperature inputs to a strictly-positive fp32 ``[N]`` tensor."""
    if temperatures is None:
        return torch.ones(n_readout, device=device, dtype=dtype)
    if isinstance(temperatures, (int, float)):
        t = float(temperatures)
    else:
        t = None
        if isinstance(temperatures, Tensor):
            if temperatures.numel() == 1:
                t = float(temperatures.reshape(()).item())
        if t is None and isinstance(temperatures, Tensor):
            temps = temperatures.to(device=device, dtype=torch.float32).reshape(-1)
            if temps.numel() != n_readout:
                raise ValueError(
                    f"temperatures has {temps.numel()} entries, expected {n_readout}."
                )
            if bool((temps <= 0.0).any()):
                raise ValueError("All temperatures must be strictly positive.")
            return temps
        if t is None:
            raise TypeError(f"Unsupported temperatures type: {type(temperatures)!r}")
    if not (t > 0.0 and math.isfinite(t)):
        raise ValueError(f"Temperature must be finite and positive, got {t!r}.")
    return torch.full((n_readout,), t, device=device, dtype=dtype)


def masked_temperature_softmax(
    raw_logits: Tensor, temperatures: Tensor, valid: Tensor
) -> Tensor:
    """Max-subtracted fp32 softmax over ``z_c / T_n`` with invalid slots forced to 0."""
    scaled = raw_logits / temperatures.reshape(-1, 1)
    scaled = torch.where(valid, scaled, torch.full_like(scaled, _NEG_INF))
    row_max = scaled.max(dim=-1).values
    # Guard fully-masked rows (contract violations) so we never emit NaNs.
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    exp = torch.exp(scaled - row_max.reshape(-1, 1))
    exp = torch.where(valid, exp, torch.zeros_like(exp))
    denom = exp.sum(dim=-1, keepdim=True)
    denom = denom.clamp_min(torch.finfo(torch.float32).tiny)
    return exp / denom


def reference_fused_option_readout(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Reference oracle for the fused option-code readout.

    Computes ``RMSNorm -> sparse row gather [N, C] dot product -> temperature
    scaling -> masked fp32 safe-softmax`` while touching only ``|C|`` active
    rows of ``vocab_weight`` (never materializing the ``[N, V]`` full-vocab
    logits).

    Args:
        hidden_states: ``[N_readout, D]`` final-layer hidden states of the
            readout tokens (any float dtype; math runs in fp32).
        option_token_ids: ``[N_readout, C_max]`` integer row indices into
            ``vocab_weight`` — vocab token ids for verbalizer ``lm_head``
            models (``[248320, D]`` / ``[151936, D]``) or ``arange(|C|)`` for
            the dedicated ``d3`` ``readout.safetensors`` matrix ``[255, D]``.
            ``-1`` marks padding slots.
        vocab_weight: ``[Rows, D]`` readout weight (``lm_head`` or readout
            matrix); both are handled by the same ``[Rows, D]`` contract.
        norm_weight: ``[D]`` final-norm weight.
        norm_add_unit_offset: ``True`` for ``Qwen3_5`` / ``d3``
            ``(1 + weight)`` RMSNorm, ``False`` for ``Qwen2`` / ``Llama``.
        temperatures: per-readout ``[N]`` tensor, scalar, or ``None`` (=1.0).

    Returns:
        ``(probs, raw_logits)`` — both fp32 ``[N_readout, C_max]`` with
        padding slots ``0.0`` / ``-inf`` respectively.
    """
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
    if norm_weight.numel() != dim:
        raise ValueError(f"norm_weight must have {dim} elements.")

    device = hidden_states.device
    ids = option_token_ids.to(device=device, dtype=torch.long)
    valid = ids >= 0
    safe_ids = ids.clamp(min=0)
    max_id = int(safe_ids.max().item()) if safe_ids.numel() else 0
    if max_id >= vocab_weight.shape[0]:
        raise ValueError(
            f"option token id {max_id} out of range for vocab_weight rows "
            f"{vocab_weight.shape[0]}."
        )

    temps = resolve_temperatures(temperatures, n_readout, device)

    x_norm = reference_rmsnorm(hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset)
    n_opts = ids.shape[1]
    rows = (
        vocab_weight.float()[safe_ids.reshape(-1)]
        .view(n_readout, n_opts, dim)
    )
    logits = torch.einsum("ncd,nd->nc", rows, x_norm)
    logits = torch.where(valid, logits, torch.full_like(logits, _NEG_INF))
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits


def full_vocab_readout_baseline(
    hidden_states: Tensor,
    option_token_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
) -> Tuple[Tensor, Tensor]:
    """Naive full-vocab ``[N, V]`` RMSNorm + MatMul + gather + softmax baseline.

    This is the pre-optimization execution path (and the micro-benchmark
    comparator): it materializes the full ``[N, V]`` logits tensor before
    slicing the ``|C|`` option rows.
    """
    device = hidden_states.device
    n_readout = hidden_states.shape[0]
    ids = option_token_ids.to(device=device, dtype=torch.long)
    valid = ids >= 0
    safe_ids = ids.clamp(min=0)
    temps = resolve_temperatures(temperatures, n_readout, device)

    x_norm = reference_rmsnorm(hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset)
    full_logits = x_norm @ vocab_weight.float().t()  # [N, V] — the wasteful matmul
    logits = torch.gather(full_logits, 1, safe_ids)
    logits = torch.where(valid, logits, torch.full_like(logits, _NEG_INF))
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits


def reference_span_pool_readout(
    hidden_states: Tensor,
    span_bounds: Tensor,
    span_row_ids: Tensor,
    vocab_weight: Tensor,
    norm_weight: Tensor,
    *,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    pooling: str = "mean",
) -> Tuple[Tensor, Tensor]:
    """Reference oracle for ``OPTION_SPAN`` pooled readout.

    Each option ``c`` of readout ``n`` owns a token span
    ``[start, end)`` (flat indices into ``hidden_states``); every span token
    is RMSNorm'ed individually in fp32, pooled (``mean`` or ``sum``), and the
    pooled vector is dotted against ``vocab_weight[span_row_ids[n, c]]``.

    Args:
        hidden_states: ``[T_total, D]`` hidden states of the whole flat batch.
        span_bounds: ``[N, C_max, 2]`` integer tensor of ``(start, end)``
            (end exclusive); ``(-1, -1)`` marks padding slots.
        span_row_ids: ``[N, C_max]`` integer rows into ``vocab_weight``
            (``arange(|C|)`` for the dedicated ``d3`` readout matrix).
        pooling: ``"mean"`` or ``"sum"``.

    Returns:
        ``(probs, raw_logits)`` fp32 ``[N, C_max]`` with the same padding
        semantics as :func:`reference_fused_option_readout`.
    """
    if pooling not in ("mean", "sum"):
        raise ValueError(f"pooling must be 'mean' or 'sum', got {pooling!r}.")
    if hidden_states.dim() != 2:
        raise ValueError(f"hidden_states must be [T, D], got {tuple(hidden_states.shape)}.")
    if span_bounds.dim() != 3 or span_bounds.shape[-1] != 2:
        raise ValueError(f"span_bounds must be [N, C, 2], got {tuple(span_bounds.shape)}.")
    total, dim = hidden_states.shape
    n_readout, n_opts = span_bounds.shape[0], span_bounds.shape[1]
    device = hidden_states.device
    bounds = span_bounds.to(device=device, dtype=torch.long)
    row_ids = span_row_ids.to(device=device, dtype=torch.long)
    valid = (bounds[..., 0] >= 0) & (bounds[..., 1] > bounds[..., 0])
    if int((row_ids[valid] >= vocab_weight.shape[0]).sum().item() + (row_ids[valid] < 0).sum().item()):
        raise ValueError("span_row_ids contain out-of-range rows on valid spans.")
    if int((bounds[..., 0][valid] < 0).sum().item()) or int(
        (bounds[..., 1][valid] > total).sum().item()
    ):
        raise ValueError("span bounds exceed hidden_states length.")

    # Normalize every token once in fp32 (per-token RMS statistics).
    x_norm = reference_rmsnorm(hidden_states, norm_weight, eps=eps, add_unit_offset=norm_add_unit_offset)

    logits = torch.full((n_readout, n_opts), _NEG_INF, device=device, dtype=torch.float32)
    safe_rows = row_ids.clamp(min=0)
    for n in range(n_readout):
        for c in range(n_opts):
            if not bool(valid[n, c]):
                continue
            start = int(bounds[n, c, 0].item())
            end = int(bounds[n, c, 1].item())
            pooled = x_norm[start:end]
            pooled = pooled.mean(dim=0) if pooling == "mean" else pooled.sum(dim=0)
            row = vocab_weight.float()[int(safe_rows[n, c].item())]
            logits[n, c] = torch.dot(pooled.reshape(-1), row.reshape(-1))

    temps = resolve_temperatures(temperatures, n_readout, device)
    probs = masked_temperature_softmax(logits, temps, valid)
    return probs, logits
