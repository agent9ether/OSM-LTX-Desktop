"""Tests for the GGUF header reader (inference.gguf.format)."""

from __future__ import annotations

from pathlib import Path

import pytest

from inference.gguf.format import read_gguf
from tests.gguf_helpers import FakeTensor, f16, f32_tensor_bytes, random_blocks, write_gguf


def test_reads_names_shapes_types_offsets_and_row_bytes(tmp_path: Path) -> None:
    f32 = FakeTensor("a.bias", (3,), "F32", f32_tensor_bytes([1.0, 2.0, 3.0]))
    half = FakeTensor("b.weight", (2, 2), "F16", f16(1.0) + f16(2.0) + f16(3.0) + f16(4.0))
    q8 = FakeTensor("c.weight", (2, 64), "Q8_0", random_blocks("Q8_0", 4, seed=1))
    path = write_gguf(tmp_path / "m.gguf", [f32, half, q8], {"config": "{}"})

    gguf = read_gguf(path)

    assert gguf.metadata == {"config": "{}"}
    by_name = {t.name: t for t in gguf.tensors}
    assert by_name["a.bias"].shape == (3,)
    assert by_name["b.weight"].shape == (2, 2)
    assert by_name["c.weight"].shape == (2, 64), "GGUF stores dims reversed; the reader restores PyTorch order"
    assert [by_name[n].qtype.name for n in ("a.bias", "b.weight", "c.weight")] == ["F32", "F16", "Q8_0"]
    assert by_name["c.weight"].row_bytes == 2 * 34
    assert by_name["c.weight"].nbytes == 4 * 34

    raw = path.read_bytes()
    for tensor in (f32, half, q8):
        parsed = by_name[tensor.name]
        assert raw[parsed.offset : parsed.offset + parsed.nbytes] == tensor.data


def test_custom_alignment_is_used_for_tensor_offsets(tmp_path: Path) -> None:
    first = FakeTensor("a", (3,), "F32", f32_tensor_bytes([1.0, 2.0, 3.0]))
    second = FakeTensor("b", (2,), "F32", f32_tensor_bytes([4.0, 5.0]))
    path = write_gguf(tmp_path / "m.gguf", [first, second], {"general.alignment": 64})

    gguf = read_gguf(path)

    raw = path.read_bytes()
    for parsed in gguf.tensors:
        assert parsed.offset % 64 == 0
    assert raw[gguf.tensors[1].offset : gguf.tensors[1].offset + 8] == second.data


def test_rejects_file_without_gguf_magic(tmp_path: Path) -> None:
    path = write_gguf(tmp_path / "m.gguf", [], magic=b"NOPE")
    with pytest.raises(ValueError, match="not a GGUF file"):
        read_gguf(path)


def test_rejects_unsupported_quant_type_by_name(tmp_path: Path) -> None:
    tensor = FakeTensor("w", (1, 32), "Q4_0", bytes(18))
    path = write_gguf(tmp_path / "m.gguf", [tensor])
    with pytest.raises(ValueError, match=r"'w' uses GGML type 2.*supported: .*Q5_K"):
        read_gguf(path)
