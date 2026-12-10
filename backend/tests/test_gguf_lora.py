"""LoRAs on packed GGUF transformers, run unfused next to each GGUFLinear (inference.gguf.lora)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from ltx_core.loader.simple_builder import LoRARequest, SimpleBuilder
from safetensors.torch import save_file
from torch import nn

import inference.gguf.lora as gguf_lora
import inference.patches.gguf_lora_adapters as lora_patch
from inference.gguf.lora import GGUFLoraError, LoraSpec, attach_lora_adapters, factors_fit_on_gpu
from inference.gguf.policy import GGUFLinear
from tests.gguf_helpers import random_blocks

IN, OUT, RANK = 64, 4, 2


def _packed_layer(seed: int = 5) -> GGUFLinear:
    layer = GGUFLinear(IN, OUT, "Q8_0", bias=False, bias_dtype=torch.float32)
    packed = torch.frombuffer(bytearray(random_blocks("Q8_0", OUT * IN // 32, seed=seed)), dtype=torch.uint8)
    layer.weight.data.copy_(packed.reshape(OUT, -1))
    return layer


class _Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = _packed_layer()
        self.to_k = nn.Linear(IN, OUT)  # a float layer: ltx-core fuses LoRAs into it, not this module


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn1 = _Attn()


class _Transformer(nn.Module):
    """The module tree a built LTX transformer has: X0Model wrapping the velocity model."""

    def __init__(self) -> None:
        super().__init__()
        self.velocity_model = nn.Module()
        self.velocity_model.transformer_blocks = nn.ModuleList([_Block()])


def _factors(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    down = (torch.randn(RANK, IN, generator=generator) * 0.1).to(torch.bfloat16)
    up = (torch.randn(OUT, RANK, generator=generator) * 0.1).to(torch.bfloat16)
    return down, up


def _lora_file(tmp_path: Path, name: str, seed: int, *, out: int = OUT, layers: tuple[str, ...] = ("to_q", "to_k")) -> Path:
    tensors: dict[str, torch.Tensor] = {}
    for offset, layer in enumerate(layers):
        down, up = _factors(seed + offset)
        if out != OUT:
            up = torch.zeros(out, RANK, dtype=torch.bfloat16)
        base = f"diffusion_model.transformer_blocks.0.attn1.{layer}"
        tensors[f"{base}.lora_A.weight"] = down
        tensors[f"{base}.lora_B.weight"] = up
    path = tmp_path / f"{name}.safetensors"
    save_file(tensors, str(path))
    return path


def test_unfused_lora_adds_exactly_the_fused_delta() -> None:
    """Bug: a LoRA's effect is wrong, scaled wrongly, or applied twice when two are stacked."""
    layer = _packed_layer()
    x = torch.randn(3, 5, IN, generator=torch.Generator().manual_seed(0))
    plain = layer(x)
    (down_a, up_a), (down_b, up_b) = _factors(1), _factors(2)
    layer.lora_adapters = [(down_a, up_a, 1.35), (down_b, up_b, -0.5)]

    delta = 1.35 * (up_a.float() @ down_a.float()) - 0.5 * (up_b.float() @ down_b.float())
    torch.testing.assert_close(layer(x) - plain, x @ delta.T, atol=1e-5, rtol=1e-4)

    layer.lora_adapters = []
    torch.testing.assert_close(layer(x), plain)


def test_attach_targets_packed_layers_and_replaces_the_previous_set(tmp_path: Path) -> None:
    """Bug: a LoRA sticks to a cached model after the user switches or removes it, or lands on the
    wrong layer."""
    model = _Transformer()
    first = _lora_file(tmp_path, "first", seed=10)
    second = _lora_file(tmp_path, "second", seed=20)
    packed = model.velocity_model.transformer_blocks[0].attn1.to_q

    report = attach_lora_adapters(model, [LoraSpec(paths=(first,), strength=0.8)])
    assert report.layers == 1  # to_k is a float layer, left to ltx-core's fuse
    (down, up, strength) = packed.lora_adapters[0]
    assert strength == 0.8
    torch.testing.assert_close(down, _factors(10)[0])
    torch.testing.assert_close(up, _factors(10)[1])

    attach_lora_adapters(model, [LoraSpec(paths=(second,), strength=1.0)])
    assert len(packed.lora_adapters) == 1
    torch.testing.assert_close(packed.lora_adapters[0][0], _factors(20)[0])

    attach_lora_adapters(model, [])
    assert packed.lora_adapters == []


def test_a_lora_for_another_model_is_refused_and_no_layer_keeps_part_of_it(tmp_path: Path) -> None:
    """Bug: loading stops halfway through a LoRA that does not fit, leaving some layers patched."""
    model = _Transformer()
    packed = model.velocity_model.transformer_blocks[0].attn1.to_q
    good = _lora_file(tmp_path, "good", seed=30)
    attach_lora_adapters(model, [LoraSpec(paths=(good,), strength=1.0)])
    wrong = _lora_file(tmp_path, "other-model", seed=40, out=OUT * 2)

    with pytest.raises(GGUFLoraError, match="other-model.safetensors does not fit this model"):
        attach_lora_adapters(model, [LoraSpec(paths=(good,), strength=1.0), LoraSpec(paths=(wrong,), strength=1.0)])

    # The previous, working set is still in place.
    assert len(packed.lora_adapters) == 1
    torch.testing.assert_close(packed.lora_adapters[0][0], _factors(30)[0])


def test_factors_go_on_the_gpu_only_when_it_has_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: a big LoRA's factors fill a nearly full card and the generation runs out of memory."""
    gib = 1024**3
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device=None: (8 * gib, 24 * gib))

    assert factors_fit_on_gpu(cuda, 1 * gib) is True
    assert factors_fit_on_gpu(cuda, 4 * gib) is False
    assert factors_fit_on_gpu(torch.device("cpu"), 1) is False
    assert gguf_lora.GPU_WORKING_RESERVE_BYTES == 5 * gib


def test_build_hook_gives_a_gguf_model_the_stages_loras_and_leaves_others_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: a generation silently runs without its LoRA, or the hook touches a bf16/fp8 model."""
    lora = _lora_file(tmp_path, "style", seed=50)

    class _Stage:
        def _prepared_builder(self) -> SimpleBuilder[object]:
            return SimpleBuilder(object, (tmp_path / "model.safetensors",), loras=(LoRARequest((lora,), 0.6),))  # type: ignore[arg-type]

    gguf_model = _Transformer()
    float_model = nn.Sequential(nn.Linear(IN, OUT))
    built: list[nn.Module] = []
    monkeypatch.setattr(lora_patch, "_orig_build_transformer", lambda _stage, *_a, **_k: built.pop())

    built.append(gguf_model)
    assert lora_patch._build_transformer(_Stage()) is gguf_model  # type: ignore[arg-type]  # pyright: ignore[reportPrivateUsage]
    (_, _, strength) = gguf_model.velocity_model.transformer_blocks[0].attn1.to_q.lora_adapters[0]
    assert strength == 0.6

    built.append(float_model)
    assert lora_patch._build_transformer(_Stage()) is float_model  # type: ignore[arg-type]  # pyright: ignore[reportPrivateUsage]
    assert not hasattr(float_model[0], "lora_adapters")
