"""OSM monkey-patch: run LoRAs unfused on packed GGUF transformer layers.

``DiffusionStage._build_transformer`` (resident builds) and ``_streaming_transformer_ctx`` (streaming
builds) are wrapped: after the model is built, every :class:`GGUFLinear` gets the factors of the
stage's requested LoRAs (``inference.gguf.lora``). A model with no packed layers is left alone, so bf16
and fp8 transformers keep ltx-core's normal fused LoRAs.

Re-verify against ``ltx_pipelines.utils.blocks.DiffusionStage`` on ltx-pipelines bumps.

Usage:
    import inference.patches.gguf_lora_adapters  # noqa: F401
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_pipelines.utils.blocks import DiffusionStage
from torch import nn

from inference.gguf.lora import LoraSpec, attach_lora_adapters, gguf_layers

_orig_build_transformer: Any = DiffusionStage._build_transformer  # pyright: ignore[reportPrivateUsage]
_orig_streaming_ctx: Any = DiffusionStage._streaming_transformer_ctx  # pyright: ignore[reportPrivateUsage]


def requested_loras(stage: DiffusionStage) -> list[LoraSpec]:
    """The LoRAs a stage's next build applies, in order."""
    builder: Any = stage._prepared_builder()  # pyright: ignore[reportPrivateUsage]
    base = builder if isinstance(builder, SimpleBuilder) else getattr(builder, "base", None)
    requests = getattr(base, "loras", ()) or ()
    return [LoraSpec(paths=tuple(request.paths), strength=float(request.strength)) for request in requests]


def _attach(stage: DiffusionStage, model: nn.Module) -> None:
    if gguf_layers(model):
        attach_lora_adapters(model, requested_loras(stage))


def _build_transformer(self: DiffusionStage, *args: Any, **kwargs: Any) -> Any:
    model = _orig_build_transformer(self, *args, **kwargs)
    _attach(self, model)
    return model


@contextmanager
def _streaming_transformer_ctx(self: DiffusionStage) -> Iterator[Any]:
    with _orig_streaming_ctx(self) as model:
        _attach(self, model)
        yield model


DiffusionStage._build_transformer = _build_transformer  # type: ignore[method-assign]
DiffusionStage._streaming_transformer_ctx = _streaming_transformer_ctx  # type: ignore[method-assign]
