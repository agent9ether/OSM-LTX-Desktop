"""OSM: LoRAs on packed GGUF transformers, run unfused next to each :class:`GGUFLinear`.

ltx-core applies a LoRA by fusing ``strength * B @ A`` into each target weight. A packed GGUF weight
cannot take that (OSM dequantizes GGML blocks but cannot requantize them), so the GGUF fuse rule
skips packed weights and this module attaches each LoRA's ``A`` and ``B`` factors to the matching
:class:`GGUFLinear`, which adds ``strength * (x @ A^T) @ B^T`` to its output. Float tensors that a LoRA
targets (outside the packed layers) are still fused by ltx-core as usual.

``attach_lora_adapters`` runs after every transformer build and replaces the adapters of every packed
layer, so a cached model reused with another LoRA set never keeps the previous one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import torch
from safetensors import safe_open
from torch import nn

from inference.gguf.policy import GGUFLinear

logger = logging.getLogger(__name__)

_FACTOR_A = ".lora_A.weight"
_FACTOR_B = ".lora_B.weight"
# LoRA files name layers from these roots; the model's own names start at the first block.
_KEY_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
_BLOCKS = "transformer_blocks."


class GGUFLoraError(ValueError):
    pass


class _Reader(Protocol):
    def keys(self) -> list[str]: ...
    def get_tensor(self, name: str) -> torch.Tensor: ...


@contextmanager
def _open(path: Path) -> Iterator[_Reader]:
    with safe_open(str(path), framework="pt") as reader:  # pyright: ignore[reportUnknownVariableType]
        yield cast(_Reader, reader)


@dataclass(frozen=True)
class LoraSpec:
    """One requested LoRA: its checkpoint shards and strength."""

    paths: tuple[Path, ...]
    strength: float


@dataclass(frozen=True)
class AttachReport:
    layers: int
    bytes: int
    on_gpu: bool


def _layer_name(name: str) -> str | None:
    """A module or LoRA key's layer path from the first transformer block on, e.g.
    ``transformer_blocks.0.attn1.to_q``; None for names outside the blocks."""
    for prefix in _KEY_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    start = name.find(_BLOCKS)
    return None if start < 0 else name[start:]


def gguf_layers(model: nn.Module) -> dict[str, GGUFLinear]:
    """Every packed layer of ``model`` by its block path."""
    layers: dict[str, GGUFLinear] = {}
    modules = cast(Iterable[tuple[str, nn.Module]], model.named_modules())
    for name, module in modules:
        if isinstance(module, GGUFLinear):
            path = _layer_name(name)
            if path is not None:
                layers[path] = module
    return layers


def _factor_pairs(path: Path) -> Iterable[tuple[str, str, str]]:
    """``(layer path, A key, B key)`` for every factor pair in one LoRA file."""
    with _open(path) as reader:
        keys = set(reader.keys())
    for key in sorted(keys):
        if not key.endswith(_FACTOR_A):
            continue
        base = key[: -len(_FACTOR_A)]
        b_key = base + _FACTOR_B
        if b_key not in keys:
            raise GGUFLoraError(f"{path.name}: {key!r} has no matching {b_key!r}")
        layer = _layer_name(base)
        if layer is not None:
            yield layer, key, b_key


def factors_fit_on_gpu(device: torch.device, factor_bytes: int) -> bool:
    """Whether ``factor_bytes`` of bf16 factors can live on ``device`` and still leave the denoiser its
    working memory. Otherwise they stay in pinned host memory and are copied in per layer."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    free, _total = torch.cuda.mem_get_info(device)
    return free - factor_bytes >= GPU_WORKING_RESERVE_BYTES


# The denoiser's activations and each layer's dequantized weight need this much on top of the
# resident weights and the factors (the resident GGUF policy reserves 6 GiB in all).
GPU_WORKING_RESERVE_BYTES = 5 * 1024**3


def attach_lora_adapters(model: nn.Module, loras: Sequence[LoraSpec]) -> AttachReport:
    """Give every packed layer of ``model`` exactly the adapters of ``loras`` (none when empty).

    Factors are bf16. They go on the layers' GPU when it has room for them and the denoiser's working
    memory (:func:`factors_fit_on_gpu`), else into pinned host memory, from which each forward copies
    them in. A LoRA built for another model (a factor that does not fit its layer) raises
    :class:`GGUFLoraError` naming the file and layer; no layer is left half-patched.
    """
    layers = gguf_layers(model)
    planned: list[tuple[GGUFLinear, torch.Tensor, torch.Tensor, float]] = []
    needed = 0
    for lora in loras:
        for path in lora.paths:
            with _open(path) as reader:
                for layer_path, a_key, b_key in _factor_pairs(path):
                    layer = layers.get(layer_path)
                    if layer is None:
                        continue  # a float layer: ltx-core fuses this one itself
                    down = reader.get_tensor(a_key)
                    up = reader.get_tensor(b_key)
                    if (
                        down.dim() != 2
                        or up.dim() != 2
                        or down.shape[1] != layer.in_features
                        or up.shape[0] != layer.out_features
                        or up.shape[1] != down.shape[0]
                    ):
                        raise GGUFLoraError(
                            f"{path.name} does not fit this model: {layer_path} is "
                            f"{layer.out_features}x{layer.in_features}, the LoRA gives "
                            f"{tuple(up.shape)} @ {tuple(down.shape)}. It is probably made for another LTX version."
                        )
                    down = down.to(dtype=torch.bfloat16)
                    up = up.to(dtype=torch.bfloat16)
                    planned.append((layer, down, up, float(lora.strength)))
                    needed += 2 * (down.numel() + up.numel())

    for layer in layers.values():
        layer.lora_adapters = []
    if not planned:
        return AttachReport(layers=0, bytes=0, on_gpu=False)
    first_device = planned[0][0].weight.device
    on_gpu = factors_fit_on_gpu(first_device, needed)
    for layer, down, up, strength in planned:
        if on_gpu:
            down, up = down.to(layer.weight.device), up.to(layer.weight.device)
        elif torch.cuda.is_available():
            down, up = down.pin_memory(), up.pin_memory()
        layer.lora_adapters.append((down, up, strength))
    logger.info(
        "[gguf-lora] %d LoRA(s): %d packed layers run them unfused (%.0f MiB of factors, %s)",
        len(loras),
        len(planned),
        needed / 1024**2,
        "on the GPU" if on_gpu else "in pinned host memory",
    )
    return AttachReport(layers=len(planned), bytes=needed, on_gpu=on_gpu)
