"""Track 5: Tensor Parallelism (TP > 1) sharded readout reduction helpers.

Supports both standard vLLM ParallelLMHead sharding layouts via compact
``[N_readout, C_max]`` fp32 ``all_reduce`` (instead of ``[N_readout, V]``):

1. **Vocab-sharded (Column-Parallel)** ``[V_local, D]`` where rank owns global
   rows ``[vocab_start, vocab_end)``;
2. **Hidden-sharded (Row-Parallel)** ``[V, D_local]`` where hidden dimension
   ``D`` is partitioned across ``TP`` ranks (including exact distributed
   sum-of-squares RMSNorm reduction when ``norm_weight`` is provided).
"""

from __future__ import annotations

from typing import Callable, Tuple

import torch
from torch import Tensor

from .op import FusedOptionReadoutOp
from .reference import masked_temperature_softmax, resolve_temperatures

__all__ = [
    "tp_vocab_sharded_option_readout",
    "tp_hidden_sharded_option_readout",
]

AllReduceFn = Callable[[Tensor], Tensor]


def _default_all_reduce(tensor: Tensor) -> Tensor:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        out = tensor.clone()
        torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM)
        return out
    return tensor


def tp_vocab_sharded_option_readout(
    hidden_states: Tensor,
    global_option_token_ids: Tensor,
    vocab_weight_shard: Tensor,
    norm_weight: Tensor | None = None,
    *,
    vocab_start: int,
    vocab_end: int | None = None,
    total_vocab_size: int | None = None,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    all_reduce_fn: AllReduceFn | None = None,
    use_triton: bool | None = None,
) -> Tuple[Tensor, Tensor]:
    """Vocab-parallel ``[V_local, D]`` fused readout with compact ``[N, C]`` SUM reduce."""
    device = hidden_states.device
    n_readout = hidden_states.shape[0]
    local_rows = vocab_weight_shard.shape[0]
    v_end = vocab_start + local_rows if vocab_end is None else int(vocab_end)
    if v_end - vocab_start != local_rows:
        raise ValueError(
            f"vocab_end - vocab_start ({v_end - vocab_start}) != shard rows ({local_rows})."
        )

    ids = global_option_token_ids.to(device=device, dtype=torch.long)
    in_shard = (ids >= vocab_start) & (ids < v_end)
    local_ids = torch.where(in_shard, ids - vocab_start, torch.full_like(ids, -1))

    op = FusedOptionReadoutOp(use_triton=use_triton)
    _, local_raw_logits = op(
        hidden_states,
        local_ids,
        vocab_weight_shard,
        norm_weight,
        eps=eps,
        norm_add_unit_offset=norm_add_unit_offset,
        temperatures=1.0,
    )
    partial_logits = torch.where(in_shard, local_raw_logits, torch.zeros_like(local_raw_logits))

    reducer = _default_all_reduce if all_reduce_fn is None else all_reduce_fn
    summed_logits = reducer(partial_logits)

    if total_vocab_size is not None:
        global_valid = (ids >= 0) & (ids < total_vocab_size)
    else:
        global_valid = ids >= 0
    raw_logits = torch.where(
        global_valid, summed_logits, torch.full_like(summed_logits, float("-inf"))
    )
    temps = resolve_temperatures(temperatures, n_readout, device)
    probs = masked_temperature_softmax(raw_logits, temps, global_valid)
    return probs, raw_logits


def tp_hidden_sharded_option_readout(
    hidden_states_shard: Tensor,
    option_token_ids: Tensor,
    vocab_weight_shard: Tensor,
    norm_weight_shard: Tensor | None = None,
    *,
    total_hidden_size: int,
    eps: float = 1e-6,
    norm_add_unit_offset: bool = False,
    temperatures: Tensor | float | None = None,
    all_reduce_fn: AllReduceFn | None = None,
) -> Tuple[Tensor, Tensor]:
    """Hidden-parallel ``[V, D_local]`` readout with exact global RMSNorm & ``[N, C]`` SUM reduce."""
    device = hidden_states_shard.device
    n_readout, d_local = hidden_states_shard.shape
    n_rows = vocab_weight_shard.shape[0]
    if vocab_weight_shard.shape[1] != d_local:
        raise ValueError("vocab_weight_shard second dim must match hidden_states_shard.")
    if norm_weight_shard is not None and norm_weight_shard.numel() != d_local:
        raise ValueError("norm_weight_shard length must match d_local.")

    reducer = _default_all_reduce if all_reduce_fn is None else all_reduce_fn
    x32 = hidden_states_shard.float()
    if norm_weight_shard is not None:
        local_sq_sum = x32.pow(2).sum(dim=-1, keepdim=True)
        global_sq_sum = reducer(local_sq_sum)
        rstd = torch.rsqrt(global_sq_sum / float(total_hidden_size) + eps)
        w = norm_weight_shard.float()
        if norm_add_unit_offset:
            w = 1.0 + w
        x_norm_shard = (x32 * rstd) * w
    else:
        x_norm_shard = x32

    ids = option_token_ids.to(device=device, dtype=torch.long)
    valid = (ids >= 0) & (ids < n_rows)
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
    n_opts = ids.shape[1]
    rows = vocab_weight_shard.float()[safe_ids.reshape(-1)].view(n_readout, n_opts, d_local)
    partial_logits = torch.einsum("ncd,nd->nc", rows, x_norm_shard)
    summed_logits = reducer(partial_logits)

    raw_logits = torch.where(valid, summed_logits, torch.full_like(summed_logits, float("-inf")))
    temps = resolve_temperatures(temperatures, n_readout, device)
    probs = masked_temperature_softmax(raw_logits, temps, valid)
    return probs, raw_logits
