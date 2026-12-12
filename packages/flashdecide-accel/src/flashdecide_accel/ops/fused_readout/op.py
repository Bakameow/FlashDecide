"""Track 5: Unified ``FusedOptionReadoutOp`` dispatch (single-GPU focus).

Dispatch contract (3-tier portability ladder):

1. ``triton`` fused kernel when Triton + CUDA are available (production GPU
   path — reads the hidden row once, no intermediate HBM writeback);
2. pure PyTorch ``reference`` implementation otherwise (CPU CI path);
3. optional explicit ``use_triton=True/False`` override for benchmarks.

The operator handles both the dedicated ``d3`` ``readout.safetensors``
``[255, D]`` matrix (``option_token_ids = arange(|C|)``) and full verbalizer
``lm_head`` ``[V, D]`` matrices (``option_token_ids`` = vocab token ids)
through the same ``[Rows, D]`` weight argument, slicing only the ``|C|``
active rows instead of materializing the ``[N, V]`` full-vocab logits.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from .reference import reference_fused_option_readout
from .triton_kernel import triton_fused_option_readout, triton_is_available

__all__ = ["FusedOptionReadoutOp"]


class FusedOptionReadoutOp:
    """Non-invasive fused readout operator (RMSNorm + sparse gather + softmax)."""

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
        option_token_ids: Tensor,
        vocab_weight: Tensor,
        norm_weight: Tensor,
        *,
        eps: float = 1e-6,
        norm_add_unit_offset: bool = False,
        temperatures: Tensor | float | None = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute ``(probs, raw_logits)`` for the option-code readout.

        See :func:`reference_fused_option_readout` for the exact numerics and
        padding semantics.
        """
        if self._prefer_triton(hidden_states.device):
            return triton_fused_option_readout(
                hidden_states,
                option_token_ids,
                vocab_weight,
                norm_weight,
                eps=eps,
                norm_add_unit_offset=norm_add_unit_offset,
                temperatures=temperatures,
            )
        return reference_fused_option_readout(
            hidden_states,
            option_token_ids,
            vocab_weight,
            norm_weight,
            eps=eps,
            norm_add_unit_offset=norm_add_unit_offset,
            temperatures=temperatures,
        )

    def forward_native(
        self,
        hidden_states: Tensor,
        option_token_ids: Tensor,
        vocab_weight: Tensor,
        norm_weight: Tensor,
        *,
        eps: float = 1e-6,
        norm_add_unit_offset: bool = False,
        temperatures: Tensor | float | None = None,
    ) -> Tuple[Tensor, Tensor]:
        """Force the portable PyTorch reference path (CPU unit-test oracle)."""
        return reference_fused_option_readout(
            hidden_states,
            option_token_ids,
            vocab_weight,
            norm_weight,
            eps=eps,
            norm_add_unit_offset=norm_add_unit_offset,
            temperatures=temperatures,
        )

    __call__ = forward
