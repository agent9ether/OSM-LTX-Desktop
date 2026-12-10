"""OSM: run the text encoder and the decoders on a second GPU.

On one 24 GB card a generation cannot hold the text encoder and the video transformer together.
Every generation therefore builds the Gemma encoder, runs it, frees it, builds the transformer,
and frees that before decode. On a 3090 a 2 s clip spent ~95 s of 144 s loading weights.

With a second card ("helper"), the video pipeline keeps:

* the main card: only the transformer (and the small upsampler / image encoder), which
  ``diffusion_stage_cache`` may then keep resident between generations;
* the helper card: the Gemma text encoder and embeddings processor, built once and kept
  resident, plus the video and audio decoders, built per decode as before.

Tensors cross cards at two points only: the prompt embeddings (a few MB) after encoding, and the
final latents before decode. Upstream's multi-GPU runner is not usable here: it needs NCCL and
``ltx_kernels``, and Windows PyTorch has neither.

``OSM_HELPER_GPU`` overrides the choice: ``off`` disables the split, a number picks that visible
CUDA index. Otherwise the largest other visible card with at least ``MIN_HELPER_TOTAL_BYTES`` is
used, so a 12 GB card (too small for the 11.5 GiB packed encoder) is never picked.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch

logger = logging.getLogger(__name__)

HELPER_GPU_ENV = "OSM_HELPER_GPU"
# Packed Q5 Gemma (11.5 GiB) + embeddings processor + encode activations + a decode tile.
MIN_HELPER_TOTAL_BYTES = 20 * 1024**3


class _DeviceProperties(Protocol):
    total_memory: int


@dataclass(frozen=True)
class CardMemory:
    index: int
    total_bytes: int


def choose_helper_index(main_index: int, cards: Sequence[CardMemory], override: str | None) -> int | None:
    """Pick the helper card's CUDA index, or None to run everything on the main card."""
    if override is not None and override.strip():
        value = override.strip().lower()
        if value in {"off", "none", "false", "no"}:
            return None
        try:
            forced = int(value)
        except ValueError:
            logger.warning("Ignoring %s=%r: expected 'off' or a CUDA index", HELPER_GPU_ENV, override)
        else:
            if forced != main_index and any(card.index == forced for card in cards):
                return forced
            logger.warning("Ignoring %s=%r: not a visible card other than the main one", HELPER_GPU_ENV, override)
            return None
    candidates = [c for c in cards if c.index != main_index and c.total_bytes >= MIN_HELPER_TOTAL_BYTES]
    if not candidates:
        return None
    return max(candidates, key=lambda c: (c.total_bytes, -c.index)).index


# Settings > GPU "Use the second GPU". The pipelines handler sets it from the setting before it
# builds a video pipeline, and the settings route when the setting changes.
_enabled = True


def set_enabled(value: bool) -> None:
    global _enabled
    _enabled = value


def is_enabled() -> bool:
    return _enabled


def helper_device_for(main: torch.device) -> torch.device | None:
    """The helper card for a pipeline whose transformer runs on ``main``, or None (switched off, or
    no second big card)."""
    return available_helper_for(main) if _enabled else None


def available_helper_for(main: torch.device) -> torch.device | None:
    """The card the split would use for ``main``, whether or not the split is switched on."""
    if main.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        cards = [
            CardMemory(
                i,
                int(cast(_DeviceProperties, torch.cuda.get_device_properties(i)).total_memory),  # type: ignore[reportUnknownMemberType]
            )
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        logger.warning("Could not list CUDA cards; running on one GPU", exc_info=True)
        return None
    # torch types ``index`` as int, but a bare ``torch.device("cuda")`` carries None.
    raw_index: object = getattr(main, "index", None)
    main_index = raw_index if isinstance(raw_index, int) else torch.cuda.current_device()
    index = choose_helper_index(main_index, cards, os.environ.get(HELPER_GPU_ENV))
    return None if index is None else torch.device("cuda", index)


def move_embeddings(outputs: list[Any], device: torch.device) -> list[Any]:
    """Move ``EmbeddingsProcessorOutput`` tuples (NamedTuples of tensors / None) to ``device``."""
    moved: list[Any] = []
    for output in outputs:
        fields = [f.to(device, non_blocking=False) if isinstance(f, torch.Tensor) else f for f in output]
        moved.append(type(output)(*fields))
    return moved


def _helper_generator(generator: Any, device: torch.device) -> Any:
    """Decode noise must come from a generator on the decoding card; reseed one from the original."""
    if not isinstance(generator, torch.Generator) or generator.device == device:
        return generator
    return torch.Generator(device=device).manual_seed(generator.initial_seed())


def install(pipeline: Any, model_paths: Any, helper: torch.device, *, encode_text: bool) -> None:
    """Rebuild ``pipeline``'s prompt encoder and decoders on ``helper``.

    ``pipeline`` is a ``DistilledPipeline``. ``encode_text`` is False when prompts are encoded
    through the API (no local Gemma), in which case only the decoders move. Either way the main card
    holds only the transformer, so it is kept loaded between generations.
    """
    from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
    from ltx_pipelines.utils.blocks import AudioDecoder, PromptEncoder, VideoDecoder
    from ltx_pipelines.utils.gpu_model import gpu_model
    from ltx_pipelines.utils.helpers import generate_enhanced_prompt

    main: torch.device = pipeline.device
    dtype: torch.dtype = pipeline.dtype

    class HelperPromptEncoder(PromptEncoder):
        """Gemma + embeddings processor built once on the helper card and kept there."""

        def __init__(self) -> None:
            super().__init__(model_paths, dtype, helper)  # type: ignore[reportUnknownMemberType]
            self._resident_encoder: Any = None
            self._resident_processor: Any = None

        @property
        def resident(self) -> bool:
            return self._resident_encoder is not None

        def _encoder(self) -> Any:
            if self._resident_encoder is None:
                logger.info("[helper-gpu] building resident text encoder on %s", helper)
                self._resident_encoder = self._build_text_encoder()
            return self._resident_encoder

        def _processor(self) -> Any:
            if self._resident_processor is None:
                logger.info("[helper-gpu] building resident embeddings processor on %s", helper)
                self._resident_processor = self._build_embeddings_processor()
            return self._resident_processor

        def __call__(
            self,
            prompts: list[str],
            *,
            enhance_first_prompt: bool = False,
            enhance_prompt_image: str | None = None,
            enhance_prompt_seed: int = 42,
            enhance_static_cache: bool = False,
        ) -> list[Any]:
            prompts = list(prompts)

            def enhance(model: Any, prompt: str) -> str:
                return generate_enhanced_prompt(
                    model,
                    prompt,
                    image_path=enhance_prompt_image,
                    seed=enhance_prompt_seed,
                    static_cache=enhance_static_cache,
                )

            with torch.cuda.device(helper):
                if enhance_first_prompt:
                    separate: bool = cast(object, self._enhancer_text_encoder_builder) is not cast(  # type: ignore[reportUnknownMemberType]
                        object, self._text_encoder_builder  # type: ignore[reportUnknownMemberType]
                    )
                    if separate:
                        enhancer_model: Any = self._build_enhancer_text_encoder()
                        with gpu_model(enhancer_model, alloc_trim_strategy=AllocatorTrimStrategy.TRIM) as enhancer:
                            prompts[0] = enhance(enhancer, prompts[0])
                    elif self._encode_model_type != "gemma3":
                        raise ValueError(
                            f"Prompt enhancement with encode root model_type={self._encode_model_type!r} "
                            "needs a separate generative Gemma checkpoint."
                        )
                    else:
                        prompts[0] = enhance(self._encoder(), prompts[0])
                raw_outputs = self._encoder().encode(prompts)
                processor = self._processor()
                result = [processor.process_hidden_states(hs, mask) for hs, mask in raw_outputs]
            return move_embeddings(result, main)

    class HelperVideoDecoder(VideoDecoder):
        def __call__(self, latent: torch.Tensor, *args: Any, **kwargs: Any) -> Iterator[torch.Tensor]:
            if "generator" in kwargs:
                kwargs["generator"] = _helper_generator(kwargs["generator"], helper)
            elif len(args) >= 2:
                args = (args[0], _helper_generator(args[1], helper), *args[2:])
            with torch.cuda.device(helper):
                chunks = super().__call__(latent.to(helper), *args, **kwargs)
            return _on_device(chunks, helper)

    class HelperAudioDecoder(AudioDecoder):
        def __call__(self, latent: torch.Tensor) -> Any:
            with torch.cuda.device(helper):
                return super().__call__(latent.to(helper))

    old_video = pipeline.video_decoder
    pipeline.video_decoder = HelperVideoDecoder(
        model_paths.video_vae(),
        dtype,
        helper,
        diffvae_optimization=old_video.diffvae_optimization,
    )
    pipeline.audio_decoder = HelperAudioDecoder(model_paths.audio_vae(), dtype, helper)
    if encode_text:
        pipeline.prompt_encoder = HelperPromptEncoder()
    # Nothing but the transformer builds on the main card now: the decoders are on the helper, and the
    # prompt is encoded either there or by the LTX API (then no local encoder is built at all). Keep the
    # transformer across generations. Switching between API and local encoding builds a new pipeline.
    from inference.patches import diffusion_stage_cache

    diffusion_stage_cache.keep_between_generations(pipeline.stage)
    logger.info(
        "[helper-gpu] %s on %s; transformer stays on %s",
        "text encoder and decoders" if encode_text else "decoders",
        helper,
        main,
    )


def summary(pipeline: Any) -> str:
    """Plain description of what ``pipeline`` keeps on its helper card right now."""
    encoder: object = getattr(pipeline, "prompt_encoder", None)
    resident: object = getattr(encoder, "resident", None)
    if resident is True:
        return "Text encoder (kept loaded) + video/audio decoders"
    if resident is False:
        return "Text encoder (loads on first generation) + video/audio decoders"
    return "Video/audio decoders"


def _on_device(chunks: Iterator[torch.Tensor], device: torch.device) -> Iterator[torch.Tensor]:
    """Keep the helper card current while the lazy decode iterator runs."""
    while True:
        with torch.cuda.device(device):
            try:
                chunk = next(chunks)
            except StopIteration:
                return
        yield chunk
