"""OSM: the Images page. See handlers/image_studio_handler.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import ImageStudioFailureResponse, ImageStudioCatalogResponse
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["image-studio"])


@router.get("/image-studio/catalog", response_model=ImageStudioCatalogResponse)
def route_image_studio_catalog(handler: AppHandler = Depends(get_state_service)) -> ImageStudioCatalogResponse:
    """The image models and LoRAs the Images page can use now."""
    return handler.image_studio.catalog()


@router.get("/image-studio/failures/{generation_id}", response_model=ImageStudioFailureResponse)
def route_image_studio_failure(
    generation_id: str, handler: AppHandler = Depends(get_state_service)
) -> ImageStudioFailureResponse:
    """Why a ComfyUI image failed, in ComfyUI's words."""
    return handler.image_studio.failure(generation_id)
