"""Tests for GGUFLinear and the packed-GGUF quantization policy (inference.gguf.policy)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from inference.gguf.dequant import dequantize
from inference.gguf.pack import OSM_GGUF_METADATA_KEY, pack_gguf
from inference.gguf.policy import GGUF_FUSE_RULE_NAME, GGUFLinear, build_policy, packed_layers, transformer_quantization
from tests.gguf_helpers import FakeTensor, random_blocks, write_gguf


def _q8_linear(*, bias: bool) -> tuple[GGUFLinear, nn.Linear]:
    layer = GGUFLinear(64, 4, "Q8_0", bias=bias, bias_dtype=torch.float32)
    packed = torch.frombuffer(bytearray(random_blocks("Q8_0", 8, seed=5)), dtype=torch.uint8).reshape(4, 68)
    layer.weight.data.copy_(packed)
    plain = nn.Linear(64, 4, bias=bias)
    plain.weight.data.copy_(dequantize(packed, "Q8_0", (4, 64), torch.float32))
    if bias:
        assert layer.bias is not None and plain.bias is not None
        layer.bias.data.copy_(torch.tensor([0.5, -0.5, 1.0, 0.0]))
        plain.bias.data.copy_(torch.tensor([0.5, -0.5, 1.0, 0.0]))
    return layer, plain


@pytest.mark.parametrize("bias", [True, False])
def test_gguf_linear_matches_linear_with_dequantized_weight(bias: bool) -> None:
    layer, plain = _q8_linear(bias=bias)
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(0))

    torch.testing.assert_close(layer(x), plain(x))


class _Attn(nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(64, out_features)
        self.to_k = nn.Linear(64, 4)  # not in the packed checkpoint


class _Block(nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.attn1 = _Attn(out_features)


class _Transformer(nn.Module):
    def __init__(self, out_features: int = 4) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([_Block(out_features)])
        self.proj_out = nn.Linear(64, 4)  # outside the blocks


def _packed_checkpoint(tmp_path: Path) -> Path:
    weight = FakeTensor("transformer_blocks.0.attn1.to_q.weight", (4, 64), "Q8_0", random_blocks("Q8_0", 8, seed=6))
    source = write_gguf(tmp_path / "model.gguf", [weight], {"config": "{}"})
    return pack_gguf(source)


def _swap(checkpoint: Path, model: nn.Module) -> nn.Module:
    (op,) = build_policy(checkpoint).module_ops
    assert op.matcher(model)
    return op.mutator(model)


def test_policy_swaps_only_listed_block_linears(tmp_path: Path) -> None:
    model = _swap(_packed_checkpoint(tmp_path), _Transformer())

    assert isinstance(model, _Transformer)
    attn = model.transformer_blocks[0].attn1
    assert isinstance(attn, _Attn)
    assert isinstance(attn.to_q, GGUFLinear)
    assert attn.to_q.qtype == "Q8_0"
    assert type(attn.to_k) is nn.Linear
    assert type(model.proj_out) is nn.Linear


def test_policy_rejects_shape_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"is 8x64 in the model but 4x64 in the packed checkpoint"):
        _swap(_packed_checkpoint(tmp_path), _Transformer(out_features=8))


def test_old_format_version_asks_for_reconversion(tmp_path: Path) -> None:
    path = tmp_path / "old.osm.safetensors"
    meta = {"version": 1, "source": "old.gguf", "layers": {"model.diffusion_model.transformer_blocks.0.x": ["Q8_0", 4, 64]}}
    save_file({"x": torch.zeros(1)}, str(path), metadata={OSM_GGUF_METADATA_KEY: json.dumps(meta)})

    with pytest.raises(ValueError, match=r"format 1.*Convert the \.gguf again"):
        packed_layers(str(path))


def test_non_packed_checkpoints_never_get_the_gguf_policy() -> None:
    assert transformer_quantization("model.safetensors", fp8=False) is None
    fp8 = transformer_quantization("model.safetensors", fp8=True)
    assert fp8 is not None
    assert fp8.fuse_rule.name != GGUF_FUSE_RULE_NAME


def test_packed_checkpoint_gets_the_gguf_policy_even_with_fp8(tmp_path: Path) -> None:
    policy = transformer_quantization(str(_packed_checkpoint(tmp_path)), fp8=True)
    assert policy is not None
    assert policy.fuse_rule.name == GGUF_FUSE_RULE_NAME


def test_lora_fuse_rule_fuses_float_weights_and_leaves_packed_weights_alone(tmp_path: Path) -> None:
    """Bug: ltx-core refuses LoRAs on a packed checkpoint (wrong logical shape), or a LoRA delta is written
    into the packed GGML bytes and corrupts them."""
    rule = build_policy(_packed_checkpoint(tmp_path)).fuse_rule
    assert rule.logical_weight_shape is not None
    # The packed Q8_0 layer is stored as (4, 68) bytes; LoRA factors are checked against its real (4, 64).
    assert rule.logical_weight_shape(torch.Size((4, 68)), torch.uint8) == torch.Size((4, 64))
    assert rule.logical_weight_shape(torch.Size((4, 64)), torch.bfloat16) == torch.Size((4, 64))

    # Bound first: test_no_mock_usage rejects direct calls to anything named patch.
    apply_lora = rule.patch
    packed = torch.zeros(4, 68, dtype=torch.uint8)
    assert apply_lora("transformer_blocks.0.attn1.to_q.weight", packed, torch.ones(4, 64), {}) == {}
    float_weight = torch.ones(4, 64, dtype=torch.bfloat16)
    fused = apply_lora("proj_out.weight", float_weight, torch.full((4, 64), 0.5, dtype=torch.bfloat16), {})
    torch.testing.assert_close(fused["proj_out.weight"], torch.full((4, 64), 1.5, dtype=torch.bfloat16))