"""OSM: Settings > Models > GGUF models. Desktop only: these routes write and delete model files."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path

from api_types import (
    GgufImportProgress,
    GgufImportRequest,
    GgufModelsResponse,
    GgufUseTextEncoderRequest,
    GgufUseTransformerRequest,
    StatusResponse,
)
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api/gguf-models", tags=["gguf-models"])


@router.get("", response_model=GgufModelsResponse)
def route_list_gguf_models(handler: AppHandler = Depends(get_state_service)) -> GgufModelsResponse:
    return handler.gguf_models.list_models()


@router.post("/import", response_model=GgufImportProgress)
def route_import_gguf_model(
    req: GgufImportRequest, handler: AppHandler = Depends(get_state_service)
) -> GgufImportProgress:
    return handler.gguf_models.start_import(req.gguf_path)


@router.post("/import/cancel", response_model=StatusResponse)
def route_cancel_gguf_import(handler: AppHandler = Depends(get_state_service)) -> StatusResponse:
    handler.gguf_models.cancel_import()
    return StatusResponse(status="ok")


@router.post("/import/dismiss", response_model=StatusResponse)
def route_dismiss_gguf_import(handler: AppHandler = Depends(get_state_service)) -> StatusResponse:
    handler.gguf_models.dismiss_import()
    return StatusResponse(status="ok")


@router.post("/transformer", response_model=StatusResponse)
def route_use_gguf_transformer(
    req: GgufUseTransformerRequest, handler: AppHandler = Depends(get_state_service)
) -> StatusResponse:
    handler.gguf_models.use_transformer(req.file_name)
    return StatusResponse(status="ok")


@router.post("/text-encoder", response_model=StatusResponse)
def route_use_gguf_text_encoder(
    req: GgufUseTextEncoderRequest, handler: AppHandler = Depends(get_state_service)
) -> StatusResponse:
    handler.gguf_models.use_text_encoder(req.file_name)
    return StatusResponse(status="ok")


@router.delete("/{file_name}", response_model=StatusResponse)
def route_delete_gguf_model(
    file_name: str = Path(..., min_length=1, max_length=255),
    handler: AppHandler = Depends(get_state_service),
) -> StatusResponse:
    handler.gguf_models.delete_model(file_name)
    return StatusResponse(status="ok")
