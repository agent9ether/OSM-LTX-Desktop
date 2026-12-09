"""OSM monkey-patch: keep a packed GGUF transformer resident on the GPU instead of streaming it.

The runtime policy streams the transformer from host RAM on every card without hardware fp8 (all
pre-Ada NVIDIA GPUs), because the bf16 transformer (~39 GiB) cannot stay resident. A packed GGUF
transformer is far smaller (~17 GiB for Q5_K_M), so on a 24 GiB card it fits with room for
activations. Streaming it anyway re-reads the checkpoint for every stage and holds it in host RAM.

``DiffusionStage.from_checkpoint`` is wrapped: for a packed GGUF checkpoint whose weights leave at
least ``_ACTIVATION_HEADROOM_BYTES`` of the device's total memory free, the transformer gets a plain
(non-streaming) builder. Only the transformer stage changes; the text encoder, VAEs and upsampler
keep the job's offload mode. With a plain builder, ``diffusion_stage_cache`` keeps the built
transformer across the stages of one generation (it is enabled for GGUF checkpoints regardless of
the Settings toggle) and frees it before the next generation and before VAE decode.

Re-verify against ``ltx_pipelines.utils.blocks.DiffusionStage.from_checkpoint`` on ltx-pipelines bumps.

Usage:
    import inference.patches.gguf_resident_transformer  # noqa: F401
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.types import OffloadMode

from inference.gguf.policy import is_packed_checkpoint

logger = logging.getLogger(__name__)

# Activations, the stage-2 upsampler and the per-layer dequantized weight need this much on top of
# the resident packed weights. 540p-1080p distilled jobs peaked well under it while streaming.
_ACTIVATION_HEADROOM_BYTES = 6 * 1024**3

_orig_from_checkpoint: Any = DiffusionStage.__dict__["from_checkpoint"].__func__


def resident_fits(checkpoint_path: str, device: torch.device) -> bool:
    """Whether ``checkpoint_path`` can stay resident on ``device`` with activation headroom."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    total = torch.cuda.get_device_properties(device).total_memory
    return os.path.getsize(checkpoint_path) + _ACTIVATION_HEADROOM_BYTES <= total


def _from_checkpoint(cls: type[DiffusionStage], checkpoint_path: str, *args: Any, **kwargs: Any) -> DiffusionStage:
    offload_mode = kwargs.get("offload_mode", OffloadMode.NONE)
    device: object = kwargs.get("device", args[1] if len(args) > 1 else None)
    if isinstance(device, str):
        device = torch.device(device)
    if (
        offload_mode != OffloadMode.NONE
        and is_packed_checkpoint(checkpoint_path)
        and isinstance(device, torch.device)
        and resident_fits(checkpoint_path, device)
    ):
        logger.info("[gguf] keeping packed GGUF transformer resident on %s (was %s)", device, offload_mode)
        kwargs["offload_mode"] = OffloadMode.NONE
    return _orig_from_checkpoint(cls, checkpoint_path, *args, **kwargs)


DiffusionStage.from_checkpoint = classmethod(_from_checkpoint)  # type: ignore[method-assign, assignment]
