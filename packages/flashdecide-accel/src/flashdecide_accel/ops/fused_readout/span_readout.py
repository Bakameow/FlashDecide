"""Track 5: ``OPTION_SPAN`` pooled readout op + span tensor construction helpers.

Bridges the frozen ``DecisionForwardMetadata.option_span_flat_ranges``
(per-readout, per-option ``(start, end)`` flat token ranges) into the padded
dense tensors consumed by the reference / Triton span-pool kernels, and
exposes :class:`FusedSpanPoolReadoutOp` with the same triton -> reference
dispatch contract as :class:`~flashdecide_accel.ops.fused_readout.op.FusedOptionReadoutOp`.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor

from .reference import reference_span_pool_readout
from .triton_kernel import triton_is_available, triton_span_pool_readout

__all__ = [
    "build_padded_span_tensors",
    "FusedSpanPoolReadoutOp",
]


def build_padded_span_tensors(
    option_span_flat_ranges: Sequence[Sequence[Tuple[int, int]]],
    span_row_ids: Sequence[Sequence[int]] | None = None,
    *,
    device: torch.device | str = "cpu",
) -> Tuple[Tensor, Tensor, int]:
    """Pack ragged per-readout span ranges into padded kernel-ready tensors.

    Args:
        option_span_flat_ranges: ``ranges[n][c] = (start, end)`` (end
            exclusive); a ``None`` or empty entry marks a padded option slot.
        span_row_ids: optional explicit weight rows per ``(n, c)``; defaults
            to ``arange(C_n)`` per readout (the dedicated ``d3`` readout
            matrix convention where option index == row index).

    Returns:
        ``(span_bounds [N, C_max, 2], span_row_ids [N, C_max], c_max)`` with
        ``(-1, -1)`` / ``-1`` padding.
    """
    n = len(option_span_flat_ranges)
    if n == 0:
        raise ValueError("option_span_flat_ranges must contain at least one readout.")
    c_max = max(len(r) for r in option_span_flat_ranges)
    bounds = torch.full((n, c_max, 2), -1, dtype=torch.long)
    rows = torch.full((n, c_max), -1, dtype=torch.long)
    for i, ranges in enumerate(option_span_flat_ranges):
        if ranges is None:
            continue
        for j, rng in enumerate(ranges):
            if rng is None:
                continue
            start, end = int(rng[0]), int(rng[1])
            if end <= start:
                raise ValueError(
                    f"Invalid span ({start}, {end}) at readout {i} option {j}: end must exceed start."
                )
            bounds[i, j, 0] = start
            bounds[i, j, 1] = end
            if span_row_ids is not None:
                rows[i, j] = int(span_row_ids[i][j])
            else:
                rows[i, j] = j
    return bounds.to(device), rows.to(device), c_max


class FusedSpanPoolReadoutOp:
    """Dispatching operator for the ``OPTION_SPAN`` pooled readout.

    Tries the fused Triton kernel first (single pass over span tokens with
    in-register fp32 per-token RMSNorm + pooling + dot + safe-softmax) and
    falls back to the pure PyTorch reference on CPU-only nodes.
    """

    def __init__(self, use_triton: bool | None = None) -> None:
        self.use_triton = use_triton

    def _prefer_triton(self, device: torch.device) -> bool:
        if self.use_triton is False:
            return False
        if self.use_triton is True:
            if not triton_is_available(device):
                raise RuntimeError(
                    "use_triton=True but Triton/CUDA is unavailable on this node."
                )
            return True
        return triton_is_available(device)

    def forward(
        self,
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
        if self._prefer_triton(hidden_states.device):
            return triton_span_pool_readout(
                hidden_states,
                span_bounds,
                span_row_ids,
                vocab_weight,
                norm_weight,
                eps=eps,
                norm_add_unit_offset=norm_add_unit_offset,
                temperatures=temperatures,
                pooling=pooling,
            )
        return reference_span_pool_readout(
            hidden_states,
            span_bounds,
            span_row_ids,
            vocab_weight,
            norm_weight,
            eps=eps,
            norm_add_unit_offset=norm_add_unit_offset,
            temperatures=temperatures,
            pooling=pooling,
        )

    def forward_native(
        self,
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
        """Force the portable PyTorch reference path (CPU unit-test oracle)."""
        return reference_span_pool_readout(
            hidden_states,
            span_bounds,
            span_row_ids,
            vocab_weight,
            norm_weight,
            eps=eps,
            norm_add_unit_offset=norm_add_unit_offset,
            temperatures=temperatures,
            pooling=pooling,
        )

    __call__ = forward
