"""OSM: the Videos page's catalog: ComfyUI's Wan and H3 models and their LoRAs."""

from __future__ import annotations

import threading
from collections.abc import Callable

from api_types import (
    ComfyVideoModelSource,
    FreeComfyUIResponse,
    ImageStudioFailureResponse,
    VideoStudioCatalogResponse,
)
from services.comfyui.comfyui_client import ComfyUIClient, ComfyUIError
from services.features.video.comfy_video import MSR_GUIDE_NODE, catalog_models, family_defaults, msr_lora, video_loras

_MODEL_SOURCES: tuple[ComfyVideoModelSource, ...] = ("diffusion_models", "unet_gguf")


class VideoStudioHandler:
    def __init__(
        self,
        client: ComfyUIClient | None,
        comfyui_url: Callable[[], str],
        free_ram_gb: Callable[[], float | None],
        release_mode: Callable[[], str] = lambda: "keep",
        restart_script_set: Callable[[], bool] = lambda: False,
        free_now: Callable[[], bool] = lambda: False,
    ) -> None:
        self._client = client
        self._comfyui_url = comfyui_url
        self._free_ram_gb = free_ram_gb
        self._release_mode = release_mode
        self._restart_script_set = restart_script_set
        self._free_now = free_now
        self._failures_lock = threading.Lock()
        # generation id -> why its ComfyUI video failed. In memory: a restart forgets them.
        self._failures: dict[str, str] = {}

    def record_failure(self, generation_id: str, message: str) -> None:
        with self._failures_lock:
            self._failures[generation_id] = message

    def failure(self, generation_id: str) -> ImageStudioFailureResponse:
        with self._failures_lock:
            return ImageStudioFailureResponse(message=self._failures.get(generation_id))

    def catalog(self) -> VideoStudioCatalogResponse:
        url = self._comfyui_url()
        free = self._free_ram_gb()
        addon = self._client.has_free_models(url) if self._client is not None else False
        if self._client is None:
            return VideoStudioCatalogResponse(
                comfyuiUrl=url,
                comfyuiReachable=False,
                comfyuiError="ComfyUI videos are not available in this build.",
                models=[],
                families=family_defaults([]),
                loras=[],
                freeRamGb=free,
                releaseMode=self._release_mode(),
                restartScriptSet=self._restart_script_set(),
                freeAddonInstalled=addon,
            )
        try:
            lists: dict[ComfyVideoModelSource, tuple[str, ...]] = {
                source: self._client.list_models(url, source) for source in _MODEL_SOURCES
            }
            loras = self._client.list_models(url, "loras")
        except ComfyUIError as exc:
            return VideoStudioCatalogResponse(
                comfyuiUrl=url,
                comfyuiReachable=False,
                comfyuiError=str(exc),
                models=[],
                families=family_defaults([]),
                loras=[],
                freeRamGb=free,
                releaseMode=self._release_mode(),
                restartScriptSet=self._restart_script_set(),
                freeAddonInstalled=addon,
            )
        return VideoStudioCatalogResponse(
            comfyuiUrl=url,
            comfyuiReachable=True,
            models=catalog_models(lists, msr_ready=msr_lora(loras) is not None and self._client.has_node(url, MSR_GUIDE_NODE)),
            families=family_defaults(loras),
            loras=video_loras(loras),
            freeRamGb=free,
                releaseMode=self._release_mode(),
                restartScriptSet=self._restart_script_set(),
                freeAddonInstalled=addon,
        )

    def free_comfyui(self) -> FreeComfyUIResponse:
        """The user's "Free ComfyUI memory": the add-on, else a restart when a script is set."""
        try:
            freed = self._free_now()
        except ComfyUIError as exc:
            return FreeComfyUIResponse(freed=False, message=str(exc))
        if freed:
            return FreeComfyUIResponse(freed=True, message="ComfyUI's models are freed.")
        return FreeComfyUIResponse(
            freed=False,
            message="Nothing could free ComfyUI: install the osm_free_vram add-on or set a restart script in Settings.",
        )
