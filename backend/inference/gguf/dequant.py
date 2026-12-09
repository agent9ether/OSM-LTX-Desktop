"""Dequantize GGML blocks with plain PyTorch ops (runs on whatever device the bytes are on).

Each function takes ``blocks``: a ``uint8`` tensor of shape ``(n_blocks, block_bytes)`` and returns
``float32`` values of shape ``(n_blocks, block_elems)``. Layouts follow ggml's ``block_q*`` structs and
``dequantize_row_q*`` reference code.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from inference.gguf.format import QUANT_TYPES_BY_NAME


def _half(raw: torch.Tensor) -> torch.Tensor:
    """``(n, 2)`` little-endian bytes to ``(n, 1)`` float32."""
    return raw.contiguous().view(torch.float16).to(torch.float32)


def _scale_min_k4(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack the 12-byte K-quant scale field into 8 six-bit scales and 8 six-bit mins."""
    q = scales.to(torch.int32)
    low_sc = q[:, 0:4] & 63
    low_mn = q[:, 4:8] & 63
    high_sc = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    high_mn = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return torch.cat((low_sc, high_sc), dim=1).float(), torch.cat((low_mn, high_mn), dim=1).float()


def dequant_q8_0(blocks: torch.Tensor) -> torch.Tensor:
    d = _half(blocks[:, 0:2])
    qs = blocks[:, 2:34].contiguous().view(torch.int8).to(torch.float32)
    return d * qs


def _nibbles(qs: torch.Tensor) -> torch.Tensor:
    """``(n, 128)`` bytes to ``(n, 8, 32)``: per 32-byte chunk, low nibbles then high nibbles."""
    chunks = qs.reshape(-1, 4, 32)
    return torch.stack((chunks & 0xF, chunks >> 4), dim=2).reshape(-1, 8, 32)


def dequant_q4_k(blocks: torch.Tensor) -> torch.Tensor:
    d = _half(blocks[:, 0:2])
    dmin = _half(blocks[:, 2:4])
    sc, mn = _scale_min_k4(blocks[:, 4:16])
    q = _nibbles(blocks[:, 16:144]).to(torch.float32)
    y = (d * sc).unsqueeze(-1) * q - (dmin * mn).unsqueeze(-1)
    return y.reshape(-1, 256)


def dequant_q5_k(blocks: torch.Tensor) -> torch.Tensor:
    d = _half(blocks[:, 0:2])
    dmin = _half(blocks[:, 2:4])
    sc, mn = _scale_min_k4(blocks[:, 4:16])
    qh = blocks[:, 16:48]
    shifts = torch.arange(8, device=blocks.device, dtype=torch.uint8).view(1, 8, 1)
    high_bit = (qh.unsqueeze(1) >> shifts) & 1  # (n, 8, 32): sub-block s takes bit s
    q = (_nibbles(blocks[:, 48:176]) | (high_bit << 4)).to(torch.float32)
    y = (d * sc).unsqueeze(-1) * q - (dmin * mn).unsqueeze(-1)
    return y.reshape(-1, 256)


def dequant_q6_k(blocks: torch.Tensor) -> torch.Tensor:
    ql = blocks[:, 0:128].reshape(-1, 2, 64)
    qh = blocks[:, 128:192].reshape(-1, 2, 32)
    scales = blocks[:, 192:208].contiguous().view(torch.int8).to(torch.float32)  # (n, 16)
    d = _half(blocks[:, 208:210])
    lo, hi = ql[:, :, :32], ql[:, :, 32:]
    q1 = (lo & 0xF) | ((qh & 3) << 4)
    q2 = (hi & 0xF) | (((qh >> 2) & 3) << 4)
    q3 = (lo >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (hi >> 4) | (((qh >> 6) & 3) << 4)
    q = torch.stack((q1, q2, q3, q4), dim=2).reshape(-1, 16, 16).to(torch.float32) - 32.0
    y = (d * scales).unsqueeze(-1) * q
    return y.reshape(-1, 256)


DEQUANTIZERS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "Q8_0": dequant_q8_0,
    "Q4_K": dequant_q4_k,
    "Q5_K": dequant_q5_k,
    "Q6_K": dequant_q6_k,
}


def dequantize(
    packed: torch.Tensor, qtype: str, shape: tuple[int, ...] | torch.Size, dtype: torch.dtype
) -> torch.Tensor:
    """Turn ``packed`` (``uint8``, one row of GGML blocks per output row) into a ``dtype`` tensor of ``shape``."""
    quant = QUANT_TYPES_BY_NAME[qtype]
    dequantizer = DEQUANTIZERS.get(qtype)
    if dequantizer is None:
        raise ValueError(f"no dequantizer for GGML type {qtype}")
    rows = 1
    for size in shape[:-1]:
        rows *= size
    expected = rows * (shape[-1] // quant.block_elems) * quant.block_bytes
    if shape[-1] % quant.block_elems or packed.numel() != expected:
        raise ValueError(
            f"{qtype} data for shape {tuple(shape)} must be {expected} bytes "
            f"(rows a multiple of {quant.block_elems}), got {packed.numel()}"
        )
    blocks = packed.reshape(-1, quant.block_bytes)
    return dequantizer(blocks).to(dtype).reshape(shape)
