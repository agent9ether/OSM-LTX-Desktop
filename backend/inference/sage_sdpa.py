"""Route ``scaled_dot_product_attention`` calls to SageAttention where it gives correct results.

Imported by ``apply_patches`` only once torch may load. Takes the attention functions as arguments so
the routing can be tested without SageAttention or a GPU.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol

import torch

logger = logging.getLogger(__name__)

SAGE_SUPPORTED_HEADDIMS = frozenset({64, 96, 128})
# SageAttention 2.2 returns NaN for part of the output when the key sequence is shorter than one
# 64-token block (measured on RTX 3090, head dims 64 and 128). LTX 2.5 hits this in the
# video-to-audio cross attention of clips under ~2.5 s (51 audio tokens for 2 s), and the NaN turns
# the whole video black. Such calls are tiny, so the default attention costs nothing.
SAGE_MIN_KEY_LEN = 64


class SageAttnFn(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_causal: bool,
        sm_scale: float | None,
        tensor_layout: str,
    ) -> torch.Tensor: ...


SdpaFn = Callable[..., torch.Tensor]


def build_sage_sdpa(sageattn: SageAttnFn, original_sdpa: SdpaFn) -> SdpaFn:
    """An SDPA replacement that uses ``sageattn`` where it is safe and ``original_sdpa`` elsewhere."""
    fallback_logged = False

    @torch.compiler.disable(recursive=True)  # type: ignore[reportUntypedFunctionDecorator]
    def sage_call(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, is_causal: bool, scale: float | None
    ) -> torch.Tensor:
        # torch.compile must not trace into sageattn's Python internals (quant.py,
        # core.py): it bakes the current call's shapes into the compiled graph's
        # guards, which then hard-fails (ConstraintViolationError) on any later call
        # with different video/audio dimensions. Disabling keeps this call eager —
        # a graph break here, not a recompile — while the surrounding transformer
        # forward stays compiled.
        return sageattn(query, key, value, is_causal=is_causal, sm_scale=scale, tensor_layout="HND")

    def patched_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        nonlocal fallback_logged
        try:
            if (
                query.dim() == 4
                and attn_mask is None
                and dropout_p == 0.0
                and query.shape[-1] in SAGE_SUPPORTED_HEADDIMS
                and key.shape[-2] >= SAGE_MIN_KEY_LEN
            ):
                return sage_call(query, key, value, is_causal, scale)
        except Exception:
            if not fallback_logged:
                logger.warning("SageAttention failed during runtime; falling back to default attention", exc_info=True)
                fallback_logged = True
        return original_sdpa(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs
        )

    return patched_sdpa
