"""Packing and loading GGUF Gemma text encoders (inference.gguf.pack, inference.gguf.policy)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch
from ltx_core.loader.sd_ops import SDOps
from safetensors import safe_open
from torch import nn

from inference.gguf import pack
from inference.gguf.dequant import dequantize
from inference.gguf.pack import OSM_GGUF_METADATA_KEY, pack_gguf
from inference.gguf.policy import GGUFLinear, text_encoder_swap_op
from tests.gguf_helpers import FakeTensor, random_blocks, write_gguf

GEMMA_CONFIG = json.dumps({"model_type": "gemma4_unified"})
METADATA: dict[str, str | int] = {
    "general.architecture": "gemma4",
    "source.safetensors.gemma_config": GEMMA_CONFIG,
}
LAYER = FakeTensor("model.layers.0.self_attn.q_proj.weight", (4, 64), "Q8_0", random_blocks("Q8_0", 8, seed=3))
PROJECTION = FakeTensor(
    "text_embedding_projection.video_aggregate_embed.weight", (2, 32), "Q8_0", random_blocks("Q8_0", 2, seed=4)
)
ASSET_TEXT = b'{"chat_template": "{{ messages }}"}'


def _i16_bytes(values: bytes | list[int]) -> bytes:
    return b"".join(struct.pack("<h", value) for value in values)


ASSET = FakeTensor("hf_asset__chat_template.jinja", (len(ASSET_TEXT),), "I16", _i16_bytes(ASSET_TEXT))


def _write(tmp_path: Path, tensors: list[FakeTensor], metadata: dict[str, str | int] = METADATA) -> Path:
    folder = tmp_path / "gguf"  # tmp_path also holds the autouse app-state folders
    folder.mkdir(exist_ok=True)
    return write_gguf(folder / "encoder.gguf", tensors, metadata)


def test_text_encoder_layer_weights_stay_packed_and_projections_are_dequantized(tmp_path: Path) -> None:
    out = pack_gguf(_write(tmp_path, [LAYER, PROJECTION, ASSET]))

    with safe_open(str(out), framework="pt") as f:
        layer = f.get_tensor(LAYER.name)
        projection = f.get_tensor(PROJECTION.name)
        metadata = f.metadata()
    osm = json.loads(metadata[OSM_GGUF_METADATA_KEY])
    assert layer.dtype == torch.uint8 and layer.numpy().tobytes() == LAYER.data
    assert osm["kind"] == "text_encoder"
    assert osm["layers"] == {"model.layers.0.self_attn.q_proj": ["Q8_0", 4, 64]}
    # The embeddings processor loads the projections without the GGUF layer swap.
    expected = dequantize(torch.frombuffer(bytearray(PROJECTION.data), dtype=torch.uint8), "Q8_0", (2, 32), torch.bfloat16)
    assert projection.dtype == torch.bfloat16 and torch.equal(projection, expected)
    assert metadata["gemma_config"] == GEMMA_CONFIG


def test_byte_assets_are_written_one_byte_per_element(tmp_path: Path) -> None:
    out = pack_gguf(_write(tmp_path, [LAYER, ASSET]))

    with safe_open(str(out), framework="pt") as f:
        asset = f.get_tensor(ASSET.name)
    assert asset.dtype == torch.uint8
    assert asset.numpy().tobytes() == ASSET_TEXT


def test_i16_tensor_with_values_outside_a_byte_is_rejected(tmp_path: Path) -> None:
    not_bytes = FakeTensor("hf_asset__tokenizer_config.json", (3,), "I16", _i16_bytes([65, 300, 66]))
    source = _write(tmp_path, [LAYER, not_bytes])

    with pytest.raises(ValueError, match="outside one byte"):
        pack_gguf(source)
    assert sorted(p.name for p in source.parent.iterdir()) == ["encoder.gguf"]


def test_chunked_dequantization_matches_whole_tensor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Five rows of 32 at two rows per chunk: two full chunks and a one-row tail.
    monkeypatch.setattr(pack, "_DEQUANT_CHUNK_ELEMS", 64)
    tall = FakeTensor("model.embed_tokens.weight", (5, 32), "Q8_0", random_blocks("Q8_0", 5, seed=5))

    out = pack_gguf(_write(tmp_path, [LAYER, tall]))

    with safe_open(str(out), framework="pt") as f:
        written = f.get_tensor(tall.name)
    whole = dequantize(torch.frombuffer(bytearray(tall.data), dtype=torch.uint8), "Q8_0", (5, 32), torch.bfloat16)
    assert torch.equal(written, whole)


def test_gguf_that_is_neither_transformer_nor_text_encoder_is_rejected(tmp_path: Path) -> None:
    source = _write(tmp_path, [LAYER], {"general.architecture": "llama"})

    with pytest.raises(ValueError, match="is neither an LTX transformer GGUF"):
        pack_gguf(source)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(64, 4)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _Tower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])


class _Encoder(nn.Module):
    """Gemma-shaped: the text layers sit deeper than the checkpoint keys say, next to another tower."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Tower()
        self.model.audio_tower = _Tower()


# Checkpoint "model.layers.N" is module "model.language_model.layers.N", as in the real key ops.
_RENAME = SDOps("test-gemma-keys").with_replacement("model.layers.", "model.language_model.layers.")


def test_text_encoder_swap_finds_layers_through_key_renaming(tmp_path: Path) -> None:
    packed = pack_gguf(_write(tmp_path, [LAYER]))
    encoder = _Encoder()

    text_encoder_swap_op(str(packed), _RENAME).mutator(encoder)

    assert isinstance(encoder.get_submodule("model.language_model.layers.0.self_attn.q_proj"), GGUFLinear)
    # Same suffix, different tower: must stay a float layer.
    assert type(encoder.get_submodule("model.audio_tower.layers.0.self_attn.q_proj")) is nn.Linear


def test_packed_layer_missing_from_text_encoder_raises(tmp_path: Path) -> None:
    packed = pack_gguf(_write(tmp_path, [LAYER]))
    wrong_rename = SDOps("test-wrong-keys").with_replacement("model.layers.", "model.vision_tower.layers.")

    with pytest.raises(ValueError, match="is not in the text encoder"):
        text_encoder_swap_op(str(packed), wrong_rename).mutator(_Encoder())


def test_encoder_with_its_own_config_keeps_it_when_a_donor_is_given(tmp_path: Path) -> None:
    """Bug: an encoder GGUF that has its own Gemma config gets it replaced by the installed encoder's."""
    donor = pack.GemmaDonor(
        path=tmp_path / "installed.osm.safetensors",
        gemma_config=json.dumps({"model_type": "someone else's"}),
        assets={"hf_asset__chat_template.jinja": b"donor template"},
        shapes={LAYER.name: LAYER.shape},
    )

    out = pack_gguf(_write(tmp_path, [LAYER, ASSET]), donor=donor)

    with safe_open(str(out), framework="pt") as f:
        metadata = f.metadata()
        template = f.get_tensor(ASSET.name).numpy().tobytes()
    assert metadata["gemma_config"] == GEMMA_CONFIG
    assert template == ASSET_TEXT


def test_tokenizer_stored_as_i8_is_written_back_byte_for_byte(tmp_path: Path) -> None:
    """Bug: an encoder whose tokenizer is stored as signed bytes (I8) is refused, or bytes above 127
    come out changed, so the tokenizer JSON no longer parses."""
    text = '{"added": "café ✓"}'.encode()  # UTF-8 bytes above 127 are negative as int8
    assert max(text) > 127
    tokenizer = FakeTensor("tokenizer_json", (len(text),), "I8", text)

    out = pack_gguf(_write(tmp_path, [LAYER, tokenizer]))

    with safe_open(str(out), framework="pt") as f:
        written = f.get_tensor("tokenizer_json")
    assert written.dtype == torch.uint8
    assert written.numpy().tobytes() == text
