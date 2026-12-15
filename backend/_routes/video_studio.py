"""OSM: the Videos page. See handlers/video_studio_handler.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import FreeComfyUIResponse, ImageStudioFailureResponse, VideoStudioCatalogResponse
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["video-studio"])


@router.get("/video-studio/catalog", response_model=VideoStudioCatalogResponse)
def route_video_studio_catalog(handler: AppHandler = Depends(get_state_service)) -> VideoStudioCatalogResponse:
    """The ComfyUI video models and LoRAs the Videos page and storyboard can use now."""
    return handler.video_studio.catalog()


@router.get("/video-studio/failures/{generation_id}", response_model=ImageStudioFailureResponse)
def route_video_studio_failure(
    generation_id: str, handler: AppHandler = Depends(get_state_service)
) -> ImageStudioFailureResponse:
    """Why a ComfyUI video failed, in ComfyUI's words."""
    return handler.video_studio.failure(generation_id)


@router.post("/video-studio/free-comfyui", response_model=FreeComfyUIResponse)
def route_free_comfyui(handler: AppHandler = Depends(get_state_service)) -> FreeComfyUIResponse:
    """Free ComfyUI's loaded models now (the osm_free_vram add-on, else a restart)."""
    return handler.video_studio.free_comfyui()
