"""OSM: the Images page's catalog: ComfyUI's image models and LoRAs, and Z-Image's LoRAs."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from api_types import ComfyImageModelSource, ImageStudioFailureResponse, ImageStudioCatalogResponse
from services.comfyui.comfyui_client import ComfyUIClient, ComfyUIError
from services.features.image.comfy_image import catalog_models, family_defaults, image_loras

IMAGE_LORAS_DIRNAME = "image-loras"
_LORA_SUFFIXES = (".safetensors",)
_MODEL_SOURCES: tuple[ComfyImageModelSource, ...] = ("diffusion_models", "unet_gguf", "checkpoints")


def z_image_loras_dir(models_dir: Path) -> Path:
    return models_dir / IMAGE_LORAS_DIRNAME


def list_z_image_loras(models_dir: Path) -> list[str]:
    root = z_image_loras_dir(models_dir)
    if not root.is_dir():
        return []
    names = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _LORA_SUFFIXES
    ]
    return sorted(names, key=str.lower)


def resolve_z_image_lora(models_dir: Path, name: str) -> Path | None:
    """The file of a Z-Image LoRA by its listed name. None for a name outside the folder or a missing file."""
    root = z_image_loras_dir(models_dir).resolve()
    candidate = (root / name).resolve()
    if root not in candidate.parents or not candidate.is_file():
        return None
    return candidate


class ImageStudioHandler:
    def __init__(
        self,
        client: ComfyUIClient | None,
        comfyui_url: Callable[[], str],
        models_dir: Callable[[], Path],
    ) -> None:
        self._client = client
        self._comfyui_url = comfyui_url
        self._models_dir = models_dir
        self._failures_lock = threading.Lock()
        # generation id -> why its ComfyUI image failed. In memory: a restart forgets them.
        self._failures: dict[str, str] = {}

    def record_failure(self, generation_id: str, message: str) -> None:
        with self._failures_lock:
            self._failures[generation_id] = message

    def failure(self, generation_id: str) -> ImageStudioFailureResponse:
        with self._failures_lock:
            return ImageStudioFailureResponse(message=self._failures.get(generation_id))

    def catalog(self) -> ImageStudioCatalogResponse:
        url = self._comfyui_url()
        models_dir = self._models_dir()
        z_loras = list_z_image_loras(models_dir)
        z_dir = str(z_image_loras_dir(models_dir))
        if self._client is None:
            return ImageStudioCatalogResponse(
                comfyuiUrl=url,
                comfyuiReachable=False,
                comfyuiError="ComfyUI images are not available in this build.",
                models=[],
                families=family_defaults([]),
                comfyLoras=[],
                zImageLoras=z_loras,
                zImageLorasDir=z_dir,
            )
        try:
            lists: dict[ComfyImageModelSource, tuple[str, ...]] = {
                source: self._client.list_models(url, source) for source in _MODEL_SOURCES
            }
            loras = self._client.list_models(url, "loras")
            encoders = self._client.list_models(url, "text_encoders") + tuple(
                name for name in self._client.list_models(url, "clip_gguf") if name.lower().endswith(".gguf")
            )
        except ComfyUIError as exc:
            return ImageStudioCatalogResponse(
                comfyuiUrl=url,
                comfyuiReachable=False,
                comfyuiError=str(exc),
                models=[],
                families=family_defaults([]),
                comfyLoras=[],
                zImageLoras=z_loras,
                zImageLorasDir=z_dir,
            )
        return ImageStudioCatalogResponse(
            comfyuiUrl=url,
            comfyuiReachable=True,
            models=catalog_models(lists),
            families=family_defaults(encoders, loras),
            comfyLoras=image_loras(loras),
            zImageLoras=z_loras,
            zImageLorasDir=z_dir,
        )
