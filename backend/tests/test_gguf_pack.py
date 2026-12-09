"""Tests for the GGUF -> .osm.safetensors converter (inference.gguf.pack)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from inference.gguf import pack
from inference.gguf.dequant import dequantize
from inference.gguf.pack import FORMAT_VERSION, OSM_GGUF_METADATA_KEY, pack_gguf
from tests.gguf_helpers import FakeTensor, f32_tensor_bytes, random_blocks, write_gguf

PREFIX = "model.diffusion_model."
BLOCK_WEIGHT = FakeTensor("transformer_blocks.0.attn1.to_q.weight", (4, 64), "Q8_0", random_blocks("Q8_0", 8, seed=1))
BLOCK_BIAS = FakeTensor("transformer_blocks.0.attn1.to_q.bias", (4,), "F32", f32_tensor_bytes([0.5, -1.0, 2.0, 0.25]))
NORM_WEIGHT = FakeTensor("transformer_blocks.0.norm.weight", (4,), "F32", f32_tensor_bytes([1.0, 1.5, 2.0, 2.5]))
SCALE_SHIFT = FakeTensor("transformer_blocks.0.scale_shift_table", (2, 3), "F32", f32_tensor_bytes([0.1] * 6))
CONNECTOR = FakeTensor("video_embeddings_connector.proj.weight", (2, 32), "Q8_0", random_blocks("Q8_0", 2, seed=2))
METADATA: dict[str, str | int] = {
    "config": json.dumps({"transformer": {"num_layers": 1}}),
    "license": "test-license",
    "model_version": "2.5",
    "general.architecture": "ltxv",
}


def _write_model(tmp_path: Path) -> Path:
    folder = tmp_path / "gguf"  # tmp_path also holds the autouse app-state folders
    folder.mkdir(exist_ok=True)
    return write_gguf(
        folder / "model.gguf", [BLOCK_WEIGHT, BLOCK_BIAS, NORM_WEIGHT, SCALE_SHIFT, CONNECTOR], METADATA
    )


def _open(path: Path):  # noqa: ANN202
    return safe_open(str(path), framework="pt")


def test_block_weights_stay_packed_with_layer_metadata(tmp_path: Path) -> None:
    out = pack_gguf(_write_model(tmp_path))

    with _open(out) as f:
        packed = f.get_tensor(PREFIX + BLOCK_WEIGHT.name)
        meta = json.loads(f.metadata()[OSM_GGUF_METADATA_KEY])
    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 2 * 34)
    assert packed.numpy().tobytes() == BLOCK_WEIGHT.data
    assert meta["version"] == FORMAT_VERSION
    assert meta["source"] == "model.gguf"
    assert meta["layers"] == {PREFIX + "transformer_blocks.0.attn1.to_q": ["Q8_0", 4, 64]}


def test_quantized_tensors_outside_blocks_are_dequantized_to_bf16(tmp_path: Path) -> None:
    out = pack_gguf(_write_model(tmp_path))

    with _open(out) as f:
        connector = f.get_tensor(PREFIX + CONNECTOR.name)
    expected = dequantize(torch.frombuffer(bytearray(CONNECTOR.data), dtype=torch.uint8), "Q8_0", (2, 32), torch.bfloat16)
    assert connector.dtype == torch.bfloat16
    assert torch.equal(connector, expected)


def test_float_tensors_are_bf16_except_scale_shift_tables(tmp_path: Path) -> None:
    out = pack_gguf(_write_model(tmp_path))

    with _open(out) as f:
        bias = f.get_tensor(PREFIX + BLOCK_BIAS.name)
        norm = f.get_tensor(PREFIX + NORM_WEIGHT.name)
        table = f.get_tensor(PREFIX + SCALE_SHIFT.name)
    assert bias.dtype == torch.bfloat16, "fp32 biases broke resident builds (format v1)"
    assert norm.dtype == torch.bfloat16
    assert table.dtype == torch.float32
    assert bias.tolist() == [0.5, -1.0, 2.0, 0.25]
    assert table.shape == (2, 3)


def test_keys_are_prefixed_and_model_metadata_is_copied(tmp_path: Path) -> None:
    out = pack_gguf(_write_model(tmp_path))

    with _open(out) as f:
        keys = set(f.keys())
        metadata = f.metadata()
    assert keys == {PREFIX + t.name for t in (BLOCK_WEIGHT, BLOCK_BIAS, NORM_WEIGHT, SCALE_SHIFT, CONNECTOR)}
    assert metadata["config"] == METADATA["config"]
    assert metadata["license"] == "test-license"
    assert metadata["model_version"] == "2.5"
    assert "general.architecture" not in metadata


def test_failed_conversion_leaves_no_output_or_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _write_model(tmp_path)

    def _boom(*_args: object) -> torch.Tensor:
        raise OSError("disk full")

    monkeypatch.setattr(pack, "_write_converted", _boom)
    with pytest.raises(OSError, match="disk full"):
        pack_gguf(source)

    assert sorted(p.name for p in source.parent.iterdir()) == ["model.gguf"]


def test_default_output_sits_next_to_the_input(tmp_path: Path) -> None:
    out = pack_gguf(_write_model(tmp_path))
    assert out == tmp_path / "gguf" / "model.osm.safetensors"
    assert out.is_file()


def test_explicit_output_path_is_used(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere" / "custom.osm.safetensors"
    target.parent.mkdir()
    assert pack_gguf(_write_model(tmp_path), target) == target
    assert target.is_file()
