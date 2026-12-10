"""Load OSM packed GGUF transformers through ltx-core's quantization hooks.

``build_policy`` reads the packed checkpoint's ``osm_gguf`` header entry and returns a
``QuantizationPolicy`` whose module operation swaps each listed ``nn.Linear`` for a :class:`GGUFLinear`
holding the packed bytes. Weights load unchanged (``U8`` into ``U8``), so block streaming sizes its
buffers from the swapped shell exactly as it does for fp8.

LoRAs: packed weights cannot take a fused LoRA delta (OSM can dequantize GGML blocks but not
requantize them), so the fuse rule fuses only the float tensors and leaves packed ones alone. Each
:class:`GGUFLinear` instead holds the LoRAs' low-rank factors and adds them in its forward
(``inference.gguf.lora`` attaches them after every build).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import cast

import torch
from torch import nn

from inference.gguf.dequant import dequantize
from inference.gguf.format import QUANT_TYPES_BY_NAME
from inference.gguf.pack import FORMAT_VERSION, OSM_GGUF_METADATA_KEY, PACKED_SUFFIX
from ltx_core.loader.checkpoint import CheckpointReader
from ltx_core.loader.lora import FLOAT_FUSE_RULE
from ltx_core.loader.module_ops import ModuleOps
from ltx_core.loader.sd_ops import SDOps
from ltx_core.loader.units import FuseRule
from ltx_core.quantization.policy import QuantizationPolicy
from ltx_core.text_encoders.gemma.encoders.base_encoder import LTXGemmaTextEncoder

_AMBIGUOUS = ""


class GGUFLinear(nn.Module):
    """``nn.Linear`` whose weight stays GGML-quantized and is dequantized for each forward."""

    in_features: int
    out_features: int
    qtype: str

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qtype: str,
        *,
        bias: bool,
        bias_dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        quant = QUANT_TYPES_BY_NAME[qtype]
        if in_features % quant.block_elems:
            raise ValueError(f"in_features {in_features} is not a multiple of the {qtype} block size")
        self.in_features = in_features
        self.out_features = out_features
        self.qtype = qtype
        row_bytes = in_features // quant.block_elems * quant.block_bytes
        self.weight = nn.Parameter(
            torch.empty(out_features, row_bytes, dtype=torch.uint8, device=device), requires_grad=False
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype, device=device), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        # Unfused LoRAs: (A of shape (rank, in), B of shape (out, rank), strength). Plain attributes, not
        # parameters, so they stay out of the state dict that ltx-core loads and caches.
        self.lora_adapters: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = dequantize(self.weight, self.qtype, (self.out_features, self.in_features), x.dtype)
        stored_bias = cast(torch.Tensor | None, self.bias)
        bias = stored_bias.to(x.dtype) if stored_bias is not None else None
        out = nn.functional.linear(x, weight, bias)
        for down, up, strength in self.lora_adapters:
            # strength * x @ (B @ A)^T, computed through the rank instead of building B @ A.
            # Factors in pinned host memory are copied in here; on the GPU these are no-ops.
            down_here = down.to(x.device, x.dtype, non_blocking=True)
            up_here = up.to(x.device, x.dtype, non_blocking=True)
            out = out + nn.functional.linear(nn.functional.linear(x, down_here), up_here) * strength
        return out

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, qtype={self.qtype}"


def is_packed_checkpoint(checkpoint_path: str | Path) -> bool:
    """Whether ``checkpoint_path`` names an OSM packed GGUF transformer."""
    return str(checkpoint_path).lower().endswith(PACKED_SUFFIX)


@lru_cache(maxsize=4)
def packed_layers(checkpoint_path: str) -> dict[str, tuple[str, int, int]]:
    """Map each packed layer's checkpoint path (no ``.weight``) to ``(qtype, out_features, in_features)``."""
    with CheckpointReader.open([Path(checkpoint_path)]) as reader:
        metadata = reader.read_checkpoint_metadata()
    entry: object = metadata.get(OSM_GGUF_METADATA_KEY)
    if isinstance(entry, str):
        entry = json.loads(entry)
    fields = cast(dict[str, object], entry) if isinstance(entry, dict) else {}
    raw_layers = fields.get("layers")
    if not isinstance(raw_layers, dict):
        raise ValueError(f"{checkpoint_path} is not an OSM packed GGUF checkpoint (no {OSM_GGUF_METADATA_KEY!r} entry)")
    if fields.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"{checkpoint_path} was packed by an older OSM (format {fields.get('version')!r}, need {FORMAT_VERSION}). "
            "Convert the .gguf again with: python -m inference.gguf.pack <file.gguf>"
        )
    layers: dict[str, tuple[str, int, int]] = {}
    for name, spec in cast(dict[str, object], raw_layers).items():
        values = cast(list[object], spec) if isinstance(spec, list) else []
        if len(values) != 3:
            raise ValueError(f"malformed packed layer entry for {name!r} in {checkpoint_path}")
        qtype, out_features, in_features = values
        if not isinstance(qtype, str) or qtype not in QUANT_TYPES_BY_NAME:
            raise ValueError(f"unsupported quant type for {name!r} in {checkpoint_path}")
        if not isinstance(out_features, int) or not isinstance(in_features, int):
            raise ValueError(f"malformed packed layer shape for {name!r} in {checkpoint_path}")
        layers[name] = (qtype, out_features, in_features)
    return layers


def _suffix_index(layers: Mapping[str, tuple[str, int, int]]) -> dict[str, str]:
    """Map every dotted suffix of each layer path to that path; a suffix shared by two layers maps to ``""``.
    Model module names drop the checkpoint's ``model.diffusion_model.`` prefix, so lookups go by suffix.
    """
    index: dict[str, str] = {}
    for path in layers:
        parts = path.split(".")
        for start in range(len(parts)):
            suffix = ".".join(parts[start:])
            index[suffix] = path if index.get(suffix, path) == path else _AMBIGUOUS
    return index


def _swap_op(checkpoint_path: str) -> ModuleOps:
    layers = packed_layers(checkpoint_path)
    index = _suffix_index(layers)

    def swap(model: nn.Module) -> nn.Module:
        replacements: list[tuple[nn.Module, str, nn.Linear, str]] = []
        # Plain nn.Linear only: an already-swapped or subclassed layer is left alone.
        linears: list[tuple[str, nn.Linear]] = [(str(n), m) for n, m in model.named_modules() if type(m) is nn.Linear]  # pyright: ignore
        for name, module in linears:
            match = index.get(name)
            if not match:
                if match == _AMBIGUOUS:
                    raise ValueError(f"packed GGUF layer name {name!r} is ambiguous")
                continue
            qtype, out_features, in_features = layers[match]
            if (module.out_features, module.in_features) != (out_features, in_features):
                raise ValueError(
                    f"{name!r} is {module.out_features}x{module.in_features} in the model but "
                    f"{out_features}x{in_features} in the packed checkpoint"
                )
            parent_name, _, attribute = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            replacements.append((parent, attribute, module, qtype))
        if not replacements:
            raise ValueError(f"no model layer matched the packed GGUF layers of {checkpoint_path}")
        for parent, attribute, linear, qtype in replacements:
            _replace_with_gguf(parent, attribute, linear, qtype)
        return model

    return ModuleOps(
        f"osm-gguf-swap:{Path(checkpoint_path).name}:{len(layers)}",
        matcher=_has_transformer_blocks,
        mutator=swap,
    )


def _replace_with_gguf(parent: nn.Module, attribute: str, linear: nn.Linear, qtype: str) -> None:
    bias = cast(torch.Tensor | None, linear.bias)
    setattr(
        parent,
        attribute,
        GGUFLinear(
            linear.in_features,
            linear.out_features,
            qtype,
            bias=bias is not None,
            bias_dtype=bias.dtype if bias is not None else torch.bfloat16,
            device=linear.weight.device,
        ),
    )


def text_encoder_swap_op(checkpoint_path: str, sd_ops: SDOps) -> ModuleOps:
    """Swap every packed layer of a GGUF text encoder for a :class:`GGUFLinear`.

    Gemma's module names are longer than its checkpoint keys, so suffix matching cannot find them.
    ``sd_ops`` is the key renaming the encoder loads with; it maps each packed key to its exact
    module. Every packed layer must be found: a missed one would load its bytes into a float layer.
    Runs after ltx-core's own module op, which creates the Gemma model inside the encoder.
    """
    layers = packed_layers(checkpoint_path)
    targets: dict[str, tuple[str, int, int]] = {}
    for key, spec in layers.items():
        model_key = sd_ops.apply_to_key(key + ".weight")
        if model_key is None:
            raise ValueError(f"the text encoder's key mapping drops packed layer {key!r}")
        targets[model_key.removesuffix(".weight")] = spec

    def swap(model: nn.Module) -> nn.Module:
        for name, (qtype, out_features, in_features) in targets.items():
            try:
                module = model.get_submodule(name)
            except AttributeError as exc:
                raise ValueError(f"packed GGUF layer {name!r} is not in the text encoder") from exc
            if type(module) is not nn.Linear:
                raise ValueError(f"packed GGUF layer {name!r} is a {type(module).__name__}, not nn.Linear")
            linear = module
            if (linear.out_features, linear.in_features) != (out_features, in_features):
                raise ValueError(
                    f"{name!r} is {linear.out_features}x{linear.in_features} in the model but "
                    f"{out_features}x{in_features} in the packed checkpoint"
                )
            parent_name, _, attribute = name.rpartition(".")
            _replace_with_gguf(model.get_submodule(parent_name) if parent_name else model, attribute, linear, qtype)
        return model

    return ModuleOps(
        f"osm-gguf-text-swap:{Path(checkpoint_path).name}:{len(targets)}",
        matcher=_is_gemma_text_encoder,
        mutator=swap,
    )


def _is_gemma_text_encoder(model: nn.Module) -> bool:
    return isinstance(model, LTXGemmaTextEncoder)


def _has_transformer_blocks(model: nn.Module) -> bool:
    return hasattr(model, "transformer_blocks")


GGUF_FUSE_RULE_NAME = "osm-gguf"


def _fuse_float_only(
    key: str, weight: torch.Tensor, delta: torch.Tensor, clean: Mapping[str, torch.Tensor]
) -> Mapping[str, torch.Tensor]:
    """Fuse LoRA deltas into float tensors as usual; leave packed (``U8``) weights untouched. Their LoRAs
    run unfused inside :class:`GGUFLinear` (see ``inference.gguf.lora``)."""
    if weight.dtype == torch.uint8:
        return {}
    return FLOAT_FUSE_RULE.patch(key, weight, delta, clean)


def build_fuse_rule(checkpoint_path: str | Path) -> FuseRule:
    """The LoRA fuse rule for ``checkpoint_path``. ltx-core checks LoRA factor shapes against each weight's
    logical shape; a packed weight is stored as ``(out, row_bytes)``, so this maps it back to ``(out, in)``."""
    logical: dict[tuple[int, int], int] = {}
    for qtype, out_features, in_features in packed_layers(str(checkpoint_path)).values():
        quant = QUANT_TYPES_BY_NAME[qtype]
        row_bytes = in_features // quant.block_elems * quant.block_bytes
        known = logical.setdefault((out_features, row_bytes), in_features)
        if known != in_features:
            raise ValueError(f"packed layers of {checkpoint_path} share a stored shape but differ in width")

    def logical_weight_shape(shape: torch.Size, dtype: torch.dtype) -> torch.Size:
        if dtype != torch.uint8 or len(shape) != 2:
            return shape
        in_features = logical.get((int(shape[0]), int(shape[1])))
        return shape if in_features is None else torch.Size((shape[0], in_features))

    return FuseRule(GGUF_FUSE_RULE_NAME, torch.bfloat16, _fuse_float_only, logical_weight_shape=logical_weight_shape)


def build_policy(checkpoint_path: str | Path) -> QuantizationPolicy:
    """Quantization policy that loads ``checkpoint_path``'s packed GGUF layers as :class:`GGUFLinear`."""
    return QuantizationPolicy(
        sd_ops=(), module_ops=(_swap_op(str(checkpoint_path)),), fuse_rule=build_fuse_rule(checkpoint_path)
    )


def transformer_quantization(checkpoint_path: str, *, fp8: bool) -> QuantizationPolicy | None:
    """The policy for loading ``checkpoint_path``: GGUF for packed files, else fp8 cast when ``fp8``, else none."""
    if is_packed_checkpoint(checkpoint_path):
        return build_policy(checkpoint_path)
    if fp8:
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy  # noqa: PLC0415

        return build_fp8_cast_policy(checkpoint_path)
    return None
