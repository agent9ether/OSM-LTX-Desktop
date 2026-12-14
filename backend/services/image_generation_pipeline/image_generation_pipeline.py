"""Image generation pipeline protocol definitions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from services.services_utils import ImagePipelineOutputLike, PILImageType


@runtime_checkable
class ImageGenerationPipeline(Protocol):
    @staticmethod
    def create(
        model_path: str,
        device: str | None = None,
    ) -> "ImageGenerationPipeline":
        ...

    def generate(
        self,
        prompt: str,
        height: int,
        width: int,
        guidance_scale: float,
        num_inference_steps: int,
        seed: int,
    ) -> ImagePipelineOutputLike:
        ...

    def edit(
        self,
        prompt: str,
        image: PILImageType,
        strength: float,
        num_inference_steps: int,
        seed: int,
    ) -> ImagePipelineOutputLike:
        ...

    def to(self, device: str) -> None:
        ...

    def set_loras(self, loras: Sequence[tuple[str, float]]) -> None:
        """OSM: the LoRA files (path, strength) the next generate uses. Empty removes them all."""
        ...
