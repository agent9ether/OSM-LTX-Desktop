"""OSM: the video editor bridge. Desktop only; see handlers/editor_bridge_handler.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import (
    EditorBridgePollRequest,
    EditorBridgePollResponse,
    EditorBridgeResultRequest,
    EditorBridgeStatusResponse,
    EditorCommandRequest,
    EditorCommandResponse,
    StatusResponse,
)
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(tags=["editor-bridge"])


@router.post("/api/editor/command", response_model=EditorCommandResponse)
async def route_editor_command(
    req: EditorCommandRequest, handler: AppHandler = Depends(get_state_service)
) -> EditorCommandResponse:
    """Run one editor command in the app window and return its result."""
    return EditorCommandResponse(result=await handler.editor_bridge.call(req.op, req.args))


@router.get("/api/editor/status", response_model=EditorBridgeStatusResponse)
def route_editor_status(handler: AppHandler = Depends(get_state_service)) -> EditorBridgeStatusResponse:
    return EditorBridgeStatusResponse(connected=handler.editor_bridge.connected)


@router.post("/api/editor-bridge/poll", response_model=EditorBridgePollResponse)
async def route_editor_bridge_poll(
    req: EditorBridgePollRequest, handler: AppHandler = Depends(get_state_service)
) -> EditorBridgePollResponse:
    """The app window's long poll for the next editor command."""
    return EditorBridgePollResponse(command=await handler.editor_bridge.next_command(req.wait_seconds))


@router.post("/api/editor-bridge/results/{command_id}", response_model=StatusResponse)
def route_editor_bridge_result(
    command_id: str, req: EditorBridgeResultRequest, handler: AppHandler = Depends(get_state_service)
) -> StatusResponse:
    delivered = handler.editor_bridge.complete(command_id, ok=req.ok, result=req.result, error=req.error)
    return StatusResponse(status="ok" if delivered else "ignored")
