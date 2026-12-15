"""Test helpers for the GGUF code: a minimal GGUF writer and reference block decoders.

The reference decoders transcribe ggml's ``dequantize_row_q*`` C loops element by element, so they
check ``inference.gguf.dequant``'s vectorized code against the format itself, not against itself.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from pathlib import Path

GGML_TYPE_IDS = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "I8": 24, "I16": 25, "BF16": 30}
BLOCK_BYTES = {"Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "Q4_0": 18}
BLOCK_ELEMS = {"Q8_0": 32, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "Q4_0": 32}


@dataclass(frozen=True)
class FakeTensor:
    name: str
    shape: tuple[int, ...]  # PyTorch order
    qtype: str
    data: bytes


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _kv(key: str, value: str | int) -> bytes:
    if isinstance(value, str):
        return _string(key) + struct.pack("<I", 8) + _string(value)
    return _string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def write_gguf(
    path: Path,
    tensors: list[FakeTensor],
    metadata: dict[str, str | int] | None = None,
    *,
    magic: bytes = b"GGUF",
) -> Path:
    """Write a GGUF v3 file. ``general.alignment`` in ``metadata`` sets the data alignment (default 32)."""
    meta = dict(metadata or {})
    alignment = meta.get("general.alignment", 32)
    assert isinstance(alignment, int)
    header = magic + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        header += _kv(key, value)
    offsets: list[int] = []
    offset = 0
    for tensor in tensors:
        offsets.append(offset)
        offset += len(tensor.data)
        offset += -offset % alignment
    for tensor, tensor_offset in zip(tensors, offsets, strict=True):
        header += _string(tensor.name) + struct.pack("<I", len(tensor.shape))
        header += b"".join(struct.pack("<Q", dim) for dim in reversed(tensor.shape))
        header += struct.pack("<IQ", GGML_TYPE_IDS[tensor.qtype], tensor_offset)
    header += b"\x00" * (-len(header) % alignment)
    body = bytearray()
    for tensor, tensor_offset in zip(tensors, offsets, strict=True):
        body += b"\x00" * (tensor_offset - len(body))
        body += tensor.data
    path.write_bytes(header + bytes(body))
    return path


def f16(value: float) -> bytes:
    return struct.pack("<e", value)


def f32_tensor_bytes(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", v) for v in values)


def random_blocks(qtype: str, n_blocks: int, seed: int) -> bytes:
    """Random quantized blocks with finite, modest half-precision scales."""
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(n_blocks):
        block = bytearray(rng.randrange(256) for _ in range(BLOCK_BYTES[qtype]))
        if qtype == "Q8_0":
            block[0:2] = f16(rng.uniform(0.01, 0.1))
        elif qtype in ("Q4_K", "Q5_K"):
            block[0:2] = f16(rng.uniform(0.001, 0.01))
            block[2:4] = f16(rng.uniform(0.001, 0.01))
        elif qtype == "Q6_K":
            block[208:210] = f16(rng.uniform(0.001, 0.01))
        out += block
    return bytes(out)


def _half(raw: bytes) -> float:
    value: float = struct.unpack("<e", raw)[0]
    return value


def _int8(byte: int) -> int:
    return byte - 256 if byte > 127 else byte


def _scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def reference_block(qtype: str, block: bytes) -> list[float]:
    """ggml's reference dequantization of one block."""
    y: list[float] = []
    if qtype == "Q8_0":
        d = _half(block[0:2])
        return [d * _int8(b) for b in block[2:34]]
    if qtype in ("Q4_K", "Q5_K"):
        d, dmin = _half(block[0:2]), _half(block[2:4])
        scales = block[4:16]
        qh = block[16:48] if qtype == "Q5_K" else b""
        ql = block[48:176] if qtype == "Q5_K" else block[16:144]
        u1, u2 = 1, 2
        for chunk, j in enumerate(range(0, 8, 2)):
            sc1, m1 = _scale_min_k4(j, scales)
            sc2, m2 = _scale_min_k4(j + 1, scales)
            q = ql[chunk * 32 : chunk * 32 + 32]
            for l in range(32):
                high = 16 if qh and qh[l] & u1 else 0
                y.append(d * sc1 * ((q[l] & 0xF) + high) - dmin * m1)
            for l in range(32):
                high = 16 if qh and qh[l] & u2 else 0
                y.append(d * sc2 * ((q[l] >> 4) + high) - dmin * m2)
            u1 <<= 2
            u2 <<= 2
        return y
    if qtype == "Q6_K":
        d = _half(block[208:210])
        out = [0.0] * 256
        for half in range(2):
            ql = block[half * 64 : half * 64 + 64]
            qh = block[128 + half * 32 : 128 + half * 32 + 32]
            sc = [_int8(b) for b in block[192 + half * 8 : 192 + half * 8 + 8]]
            base = half * 128
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
                out[base + l] = d * sc[is_] * q1
                out[base + l + 32] = d * sc[is_ + 2] * q2
                out[base + l + 64] = d * sc[is_ + 4] * q3
                out[base + l + 96] = d * sc[is_ + 6] * q4
        return out
    raise ValueError(qtype)


def reference_dequant(qtype: str, data: bytes) -> list[float]:
    size = BLOCK_BYTES[qtype]
    values: list[float] = []
    for start in range(0, len(data), size):
        values.extend(reference_block(qtype, data[start : start + size]))
    return values
