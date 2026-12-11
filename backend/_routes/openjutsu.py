"""OSM: Character Swap through the user's OpenJutsu app. See handlers/openjutsu_handler.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import CharacterSwapFailureResponse, OpenJutsuStatusResponse
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["openjutsu"])


@router.get("/openjutsu/status", response_model=OpenJutsuStatusResponse)
def route_openjutsu_status(handler: AppHandler = Depends(get_state_service)) -> OpenJutsuStatusResponse:
    """Whether OpenJutsu answers at the address in Settings and has the H3 model."""
    return handler.openjutsu.status()


@router.get("/openjutsu/failures/{generation_id}", response_model=CharacterSwapFailureResponse)
def route_character_swap_failure(
    generation_id: str, handler: AppHandler = Depends(get_state_service)
) -> CharacterSwapFailureResponse:
    """Why a Character Swap failed, in OpenJutsu's words."""
    return handler.openjutsu.failure(generation_id)
