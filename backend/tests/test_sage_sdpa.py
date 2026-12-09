"""Which attention calls the SageAttention wrapper (inference.sage_sdpa) sends to SageAttention."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from inference.sage_sdpa import SAGE_MIN_KEY_LEN, build_sage_sdpa


def _nan_below_min_key_len(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    sm_scale: float | None,
    tensor_layout: str,
) -> torch.Tensor:
    """Behaves like SageAttention 2.2 on RTX 3090: correct, except NaN for short key sequences."""
    assert tensor_layout == "HND"
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=sm_scale)
    return torch.full_like(out, float("nan")) if k.shape[-2] < SAGE_MIN_KEY_LEN else out


def _qkv(key_len: int, head_dim: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(key_len)
    q = torch.randn(1, 2, 8, head_dim, generator=generator)
    k = torch.randn(1, 2, key_len, head_dim, generator=generator)
    v = torch.randn(1, 2, key_len, head_dim, generator=generator)
    return q, k, v


def test_key_sequence_shorter_than_64_uses_default_attention() -> None:
    sdpa = build_sage_sdpa(_nan_below_min_key_len, F.scaled_dot_product_attention)

    q, k, v = _qkv(SAGE_MIN_KEY_LEN - 1)

    out = sdpa(q, k, v)

    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_custom_scale_reaches_sageattention() -> None:
    sdpa = build_sage_sdpa(_nan_below_min_key_len, F.scaled_dot_product_attention)
    q, k, v = _qkv(SAGE_MIN_KEY_LEN)

    out = sdpa(q, k, v, scale=0.5)

    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, scale=0.5), atol=1e-5)
    assert not torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-3)
