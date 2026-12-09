"""Tests for GGML block dequantization (inference.gguf.dequant) against ggml's reference loops."""

from __future__ import annotations

import pytest
import torch

from inference.gguf.dequant import dequantize
from tests.gguf_helpers import BLOCK_BYTES, BLOCK_ELEMS, f16, random_blocks, reference_dequant


def _packed(data: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def test_q8_0_is_scale_times_value_across_blocks_and_rows() -> None:
    blocks = b""
    expected: list[float] = []
    for d in (0.5, 0.25, 2.0, 0.125):  # 2 rows x 2 blocks
        values = list(range(-16, 16))
        blocks += f16(d) + bytes(v & 0xFF for v in values)
        expected += [d * v for v in values]

    out = dequantize(_packed(blocks), "Q8_0", (2, 64), torch.float32)

    assert out.flatten().tolist() == expected


@pytest.mark.parametrize("qtype", ["Q4_K", "Q5_K", "Q6_K"])
def test_k_quants_match_ggml_reference(qtype: str) -> None:
    data = random_blocks(qtype, 4, seed={"Q4_K": 11, "Q5_K": 12, "Q6_K": 13}[qtype])

    out = dequantize(_packed(data), qtype, (2, 512), torch.float32)

    expected = torch.tensor(reference_dequant(qtype, data), dtype=torch.float32).reshape(2, 512)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_k_quant_scale_entries_4_to_7_use_the_packed_high_bits() -> None:
    # Scales 4-7 and mins 4-7 combine low bits from bytes 8-11 with the top two bits of bytes 0-7.
    block = bytearray(144)
    block[0:2] = f16(1.0)
    block[2:4] = f16(1.0)
    block[4:8] = bytes([0b11_000001] * 4)  # scale j<4 = 1, high bits of scale j+4 = 3
    block[8:12] = bytes([0b10_000010] * 4)  # min j<4 = 2, high bits of min j+4 = 2
    block[12:16] = bytes([0x5A] * 4)  # low nibbles: scale j+4 = 0xA, min j+4 = 0x5
    block[16:144] = bytes([0x11] * 128)  # every quant = 1

    out = dequantize(_packed(bytes(block)), "Q4_K", (1, 256), torch.float32).reshape(8, 32)

    assert torch.all(out[:4] == 1 * 1 - 2)
    assert torch.all(out[4:] == (3 << 4 | 0xA) * 1 - (2 << 4 | 0x5))


def test_q5_k_takes_the_fifth_bit_from_qh() -> None:
    block = bytearray(176)
    block[0:2] = f16(1.0)
    block[2:4] = f16(0.0)
    block[4:8] = bytes([1] * 4)  # scales 0-3 = 1
    block[12:16] = bytes([0x01] * 4)  # scales 4-7 = 1
    block[16:48] = bytes([0b0101_0101] * 32)  # high bit set for even sub-blocks only
    # quants all zero

    out = dequantize(_packed(bytes(block)), "Q5_K", (1, 256), torch.float32).reshape(8, 32)

    assert torch.all(out[0::2] == 16)
    assert torch.all(out[1::2] == 0)


@pytest.mark.parametrize("qtype", ["Q8_0", "Q4_K", "Q5_K", "Q6_K"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_returns_requested_dtype_and_shape(qtype: str, dtype: torch.dtype) -> None:
    columns = BLOCK_ELEMS[qtype] * 2
    data = random_blocks(qtype, 6, seed=3)

    out = dequantize(_packed(data), qtype, (3, columns), dtype)

    assert out.dtype == dtype
    assert out.shape == (3, columns)


def test_size_mismatch_raises_clear_error() -> None:
    data = random_blocks("Q8_0", 3, seed=4)  # 3 blocks, shape needs 4
    with pytest.raises(ValueError, match=r"Q8_0 data for shape \(2, 64\) must be 136 bytes.*got 102"):
        dequantize(_packed(data), "Q8_0", (2, 64), torch.float32)


def test_block_tables_match_format() -> None:
    from inference.gguf.format import QUANT_TYPES_BY_NAME

    for name, size in BLOCK_BYTES.items():
        if name in QUANT_TYPES_BY_NAME:
            assert QUANT_TYPES_BY_NAME[name].block_bytes == size
