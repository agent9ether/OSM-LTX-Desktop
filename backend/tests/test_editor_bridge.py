"""The video editor bridge: commands go to the app window and its results come back to the caller."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue
from starlette.testclient import TestClient

from _routes._errors import HTTPError
from app_factory import create_app
from app_handler import AppHandler
from handlers.editor_bridge_handler import EditorBridgeHandler
from osm_mcp import editor, tools
from osm_mcp.backend import OsmBackend, OsmError


async def _window_answers(bridge: EditorBridgeHandler, answer: dict[str, JsonValue] | None = None) -> str:
    """A window that takes one command and replies with ``answer`` (default: the command's own args)."""
    command = await bridge.next_command(wait=5)
    assert command is not None
    bridge.complete(command.id, ok=True, result=answer if answer is not None else dict(command.args), error=None)
    return command.id


def test_each_caller_gets_the_result_of_its_own_command() -> None:
    """Bug: results are lost or handed to the wrong command when two calls are in flight."""

    async def scenario() -> None:
        bridge = EditorBridgeHandler()
        poll = asyncio.create_task(bridge.next_command(wait=5))  # the window is connected
        await asyncio.sleep(0)
        first = asyncio.create_task(bridge.call("get_project", {"project_id": "p-1"}))
        second = asyncio.create_task(bridge.call("get_project", {"project_id": "p-2"}))
        await asyncio.sleep(0)
        taken_first = await poll
        taken_second = await bridge.next_command(wait=5)
        assert taken_first is not None and taken_second is not None
        # The window answers in the opposite order.
        bridge.complete(taken_second.id, ok=True, result={"name": "second"}, error=None)
        bridge.complete(taken_first.id, ok=True, result={"name": "first"}, error=None)
        assert await first == {"name": "first"}
        assert await second == {"name": "second"}

    asyncio.run(scenario())


def test_command_without_an_open_window_fails_at_once(client: TestClient) -> None:
    """Bug: with the app window closed, an agent's editor call hangs instead of saying why."""
    started = time.monotonic()
    response = client.post("/api/editor/command", json={"op": "list_projects", "args": {}})

    assert response.status_code == 503
    assert response.json()["code"] == "EDITOR_NOT_CONNECTED"
    assert time.monotonic() - started < 2


def test_unanswered_command_times_out_and_its_late_answer_reaches_no_one() -> None:
    """Bug: a window that never answers hangs the call, or its late answer is taken as the result
    of the next command."""

    async def scenario() -> None:
        bridge = EditorBridgeHandler()
        poll = asyncio.create_task(bridge.next_command(wait=5))
        await asyncio.sleep(0)
        with pytest.raises(HTTPError) as timed_out:
            await bridge.call("split_clip", {"clip_id": "c-1"}, timeout=0.2)
        assert timed_out.value.code == "EDITOR_TIMEOUT"
        stale = await poll
        assert stale is not None

        next_call = asyncio.create_task(bridge.call("get_project", {"project_id": "p-1"}))
        await asyncio.sleep(0)
        assert bridge.complete(stale.id, ok=True, result={"stale": True}, error=None) is False
        await _window_answers(bridge, {"fresh": True})
        assert await next_call == {"fresh": True}

    asyncio.run(scenario())


def test_editor_refusal_reaches_the_caller_with_its_message() -> None:
    """Bug: the agent gets a bare failure instead of the editor's reason (locked track, bad time)."""

    async def scenario() -> None:
        bridge = EditorBridgeHandler()
        poll = asyncio.create_task(bridge.next_command(wait=5))
        await asyncio.sleep(0)
        call = asyncio.create_task(bridge.call("move_clip", {"clip_id": "c-1"}))
        command = await poll
        assert command is not None
        bridge.complete(command.id, ok=False, result={}, error="Track V1 is locked. Unlock it in the editor first.")
        with pytest.raises(HTTPError) as refused:
            await call
        assert refused.value.status_code == 400
        assert refused.value.code == "EDITOR_COMMAND_FAILED"
        assert refused.value.detail == "Track V1 is locked. Unlock it in the editor first."

    asyncio.run(scenario())


def _echoing_window(backend: OsmBackend, received: list[dict[str, object]], stop: threading.Event) -> None:
    """The app window: answers each editor command with the args it received."""
    while not stop.is_set():
        polled = cast(dict[str, object], backend.post("/api/editor-bridge/poll", {"wait_seconds": 0.5}))
        command = polled.get("command")
        if not isinstance(command, dict):
            continue
        command = cast(dict[str, object], command)
        received.append(command)
        backend.post(f"/api/editor-bridge/results/{command['id']}", {"ok": True, "result": command["args"]})


def _start_window(
    test_state: AppHandler, backend: OsmBackend, received: list[dict[str, object]], stop: threading.Event
) -> threading.Thread:
    """Start the echoing window and wait for its first poll, so the test's first command is not refused."""
    window = threading.Thread(target=_echoing_window, args=(backend, received, stop), daemon=True)
    window.start()
    deadline = time.monotonic() + 5
    while not test_state.editor_bridge.connected:
        if time.monotonic() > deadline:
            stop.set()
            raise AssertionError("The stand-in window never connected to the editor bridge.")
        time.sleep(0.01)
    return window


def test_add_media_from_a_generation_adds_its_outputs_and_refuses_an_unfinished_one(
    test_state: AppHandler, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    """Bug: add_media puts missing or half-written files in the project."""
    create_fake_model_files()
    # No lifespan yet, so the queue worker is not running and this job stays queued.
    idle = OsmBackend(TestClient(create_app(handler=test_state)), "http://testserver")
    queued = tools.generate_video(idle, prompt="clouds", resolution="540p")
    with pytest.raises(OsmError, match="not succeeded"):
        editor.add_media(idle, "p-1", paths=None, generation_id=cast(str, queued["id"]), name=None)

    received: list[dict[str, object]] = []
    stop = threading.Event()
    with TestClient(create_app(handler=test_state)) as client:
        backend = OsmBackend(client, "http://testserver")
        window = _start_window(test_state, backend, received, stop)
        try:
            done = tools.generate_video(backend, prompt="waves on rocks", resolution="540p")
            finished = tools.wait_for_generation(backend, cast(str, done["id"]), timeout_seconds=20, max_wait_seconds=20)
            assert finished["status"] == "succeeded"
            outputs = [cast(str, o["path"]) for o in cast(list[dict[str, object]], finished["outputs"])]

            added = editor.add_media(backend, "p-1", paths=None, generation_id=cast(str, done["id"]), name=None)
        finally:
            stop.set()
            window.join(timeout=5)

    # The queued job never reached the window; only the finished one did, with its real files.
    assert [command["op"] for command in received] == ["add_media"]
    assert added["paths"] == outputs
    assert outputs and all(Path(path).is_file() for path in outputs)
    assert added["name"] == "waves on rocks"


def _run_with_window(test_state: AppHandler, work: Callable[[OsmBackend], object]) -> list[dict[str, object]]:
    """Run ``work`` against the app with an echoing window; return the commands the window received."""
    received: list[dict[str, object]] = []
    stop = threading.Event()
    with TestClient(create_app(handler=test_state)) as client:
        backend = OsmBackend(client, "http://testserver")
        window = _start_window(test_state, backend, received, stop)
        try:
            work(backend)
        finally:
            stop.set()
            window.join(timeout=5)
    return received


def test_update_scene_sends_append_asset_version_only_when_asked(test_state: AppHandler) -> None:
    """Bug: the append option never reaches the editor, or is always sent and silently stacks versions."""
    received = _run_with_window(test_state, lambda backend: (
        editor.update_scene(backend, "p-1", "s-1", asset_id="a-1"),
        editor.update_scene(backend, "p-1", "s-1", asset_id="a-2", append_asset_version=True),
    ))

    args = [cast(dict[str, object], command["args"]) for command in received]
    assert [command["op"] for command in received] == ["update_scene", "update_scene"]
    assert "append_asset_version" not in args[0]
    assert args[1]["append_asset_version"] is True and args[1]["asset_id"] == "a-2"


def test_generate_scene_sends_the_start_frame_and_refuses_a_missing_one_before_the_window(
    test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: a typo in the frame path reaches the editor and queues a job that fails later."""
    frame = tmp_path / "24B_start.png"
    frame.write_bytes(b"png")

    def work(backend: OsmBackend) -> None:
        with pytest.raises(OsmError, match="start_frame_path .* does not exist"):
            editor.generate_scene(backend, "p-1", "s-1", start_frame_path=str(tmp_path / "missing.png"))
        editor.generate_scene(backend, "p-1", "s-1", start_frame_path=str(frame))

    received = _run_with_window(test_state, work)

    assert len(received) == 1
    assert cast(dict[str, object], received[0]["args"])["start_frame_path"] == str(frame.resolve())


def test_set_storyboard_settings_sends_only_the_fields_given(test_state: AppHandler) -> None:
    """Bug: fields left out are sent as empty values and overwrite the saved ones."""
    received = _run_with_window(test_state, lambda backend: editor.set_storyboard_settings(backend, "p-1", aspect_ratio="9:16"))

    assert len(received) == 1
    assert received[0]["args"] == {"project_id": "p-1", "aspect_ratio": "9:16"}


def test_the_backend_accepts_set_storyboard_settings_as_an_editor_command(test_state: AppHandler) -> None:
    """Bug: the backend refuses the new op as unknown, so the tool never reaches the window."""
    received = _run_with_window(test_state, lambda backend: editor.set_storyboard_settings(
        backend, "p-1", resolution="720p", fps=48, fade_out=False,
    ))

    assert [command["op"] for command in received] == ["set_storyboard_settings"]
    assert received[0]["args"] == {"project_id": "p-1", "resolution": "720p", "fps": 48, "fade_out": False}


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"aspect_ratio": "9:20"}, "aspect_ratio must be one of 16:9, 21:9, 4:3, 1:1, 9:16"),
        ({"resolution": "4k"}, "resolution must be one of 360p, 540p, 720p, 1080p"),
        ({"fps": 30}, "fps must be one of 24, 25, 48, 50"),
    ],
)
def test_set_storyboard_settings_refuses_a_value_the_storyboard_cannot_render_before_the_window(
    test_state: AppHandler, fields: dict[str, object], message: str
) -> None:
    """Bug: the MCP tool passes a value the storyboard cannot render on to the editor."""
    def work(backend: OsmBackend) -> None:
        with pytest.raises(OsmError, match=message):
            editor.set_storyboard_settings(backend, "p-1", **fields)  # pyright: ignore[reportArgumentType]

    assert _run_with_window(test_state, work) == []
