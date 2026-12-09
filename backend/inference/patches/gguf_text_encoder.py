"""OSM monkey-patch: load a packed GGUF Gemma text encoder (``*.osm.safetensors``).

``get_gemma_ops`` returns the key renaming and module ops every Gemma build uses. For a packed file the
wrapper appends :func:`inference.gguf.policy.text_encoder_swap_op`, which swaps each packed layer for a
``GGUFLinear`` after ltx-core's own op has created the Gemma model. Everything else (config, tokenizer
assets, the layer streaming of ``OffloadMode.CPU``) reads the packed file exactly like the bf16 one.

Both modules that bound ``get_gemma_ops`` by name at import are patched. Re-verify against
``ltx_core.text_encoders.gemma.encoders.encoder_configurator.get_gemma_ops`` on ltx-core bumps.

Usage:
    import inference.patches.gguf_text_encoder  # noqa: F401
"""

from __future__ import annotations

from typing import Any

import ltx_core.loader.gemma as ltx_loader_gemma
import ltx_pipelines.utils.blocks.prompt_encoder as ltx_prompt_encoder
from ltx_core.loader.module_ops import ModuleOps
from ltx_core.loader.sd_ops import SDOps
from ltx_core.text_encoders.gemma.encoders import encoder_configurator

from inference.gguf.policy import is_packed_checkpoint, text_encoder_swap_op

_orig_get_gemma_ops: Any = encoder_configurator.get_gemma_ops


def get_gemma_ops(gemma_model_path: str, **kwargs: Any) -> tuple[SDOps, tuple[ModuleOps, ...]]:
    sd_ops, module_ops = _orig_get_gemma_ops(gemma_model_path, **kwargs)
    if not is_packed_checkpoint(gemma_model_path):
        return sd_ops, module_ops
    return sd_ops, (*module_ops, text_encoder_swap_op(str(gemma_model_path), sd_ops))


ltx_prompt_encoder.get_gemma_ops = get_gemma_ops  # type: ignore[assignment]
ltx_loader_gemma.get_gemma_ops = get_gemma_ops  # type: ignore[assignment]
