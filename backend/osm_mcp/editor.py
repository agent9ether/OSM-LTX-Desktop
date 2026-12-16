"""The video editor tools: each one is a command the app window runs (handlers/editor_bridge_handler.py).

The window must be open: editor projects live there, not in the backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

from osm_mcp.backend import OsmBackend, OsmError
from osm_mcp.tools import JsonDict, get_generation

EDITOR_COMMAND_PATH = "/api/editor/command"


def command(backend: OsmBackend, op: str, **args: object) -> JsonDict:
    """Run one editor command. ``None`` arguments are left out (the editor's default applies)."""
    body: dict[str, object] = {"op": op, "args": {key: value for key, value in args.items() if value is not None}}
    response = backend.post(EDITOR_COMMAND_PATH, body)
    if not isinstance(response, dict):
        raise OsmError("OSM Desktop sent an unexpected editor response.")
    result = cast(JsonDict, response).get("result")
    if not isinstance(result, dict):
        raise OsmError("OSM Desktop sent an unexpected editor response.")
    return cast(JsonDict, result)


# OSM: the choices the Storyboard screen offers (views/editor/editor-bridge-commands.ts). Others render 16:9 / 540p.
STORYBOARD_ASPECT_RATIOS = ("16:9", "21:9", "4:3", "1:1", "9:16")
STORYBOARD_RESOLUTIONS = ("360p", "540p", "720p", "1080p")
STORYBOARD_FPS = (24, 25, 48, 50)


def set_storyboard_settings(
    backend: OsmBackend, project_id: str, *, aspect_ratio: str | None = None, resolution: str | None = None,
    fps: int | None = None, fade_out: bool | None = None,
) -> JsonDict:
    """Change the settings generate_scene renders with. Only the fields given change."""
    choices: tuple[tuple[str, object, tuple[object, ...]], ...] = (
        ("aspect_ratio", aspect_ratio, STORYBOARD_ASPECT_RATIOS),
        ("resolution", resolution, STORYBOARD_RESOLUTIONS),
        ("fps", fps, STORYBOARD_FPS),
    )
    for name, value, allowed in choices:
        if value is not None and value not in allowed:
            raise OsmError(f"{name} must be one of {', '.join(str(item) for item in allowed)}.")
    return command(
        backend, "set_storyboard_settings", project_id=project_id,
        aspect_ratio=aspect_ratio, resolution=resolution, fps=fps, fade_out=fade_out,
    )


def generation_output_paths(backend: OsmBackend, generation_id: str) -> list[str]:
    """The output files of a finished generation, for add_media."""
    generation = get_generation(backend, generation_id)
    if generation.get("status") != "succeeded":
        raise OsmError(
            f"Generation {generation_id!r} is {generation.get('status')}, not succeeded. "
            "Wait for it with wait_for_generation first."
        )
    outputs = generation.get("outputs")
    paths = [
        str(cast(JsonDict, output)["path"])
        for output in (cast(list[object], outputs) if isinstance(outputs, list) else [])
        if isinstance(output, dict) and cast(JsonDict, output).get("path")
    ]
    if not paths:
        raise OsmError(f"Generation {generation_id!r} has no output files.")
    return paths


def add_media(
    backend: OsmBackend,
    project_id: str,
    *,
    paths: list[str] | None,
    generation_id: str | None,
    name: str | None,
) -> JsonDict:
    files = list(paths or [])
    if generation_id:
        files.extend(generation_output_paths(backend, generation_id))
        if name is None:
            prompt = get_generation(backend, generation_id).get("prompt")
            name = prompt if isinstance(prompt, str) and prompt else None
    if not files:
        raise OsmError("Give paths, a generation_id, or both.")
    return command(backend, "add_media", project_id=project_id, paths=files, name=name)


def generate_scene(backend: OsmBackend, project_id: str, scene_id: str, *, start_frame_path: str | None) -> JsonDict:
    """Queue a scene's next version, optionally image-to-video from a given shot frame."""
    if start_frame_path is not None:
        frame = Path(start_frame_path).expanduser()
        if not frame.is_file():
            raise OsmError(f"start_frame_path {start_frame_path!r} does not exist or is not a file. Nothing was queued.")
        start_frame_path = str(frame.resolve())
    return command(backend, "generate_scene", project_id=project_id, scene_id=scene_id, start_frame_path=start_frame_path)


def update_scene(
    backend: OsmBackend, project_id: str, scene_id: str, *, append_asset_version: bool = False, **fields: object
) -> JsonDict:
    """Change a scene's fields; ``append_asset_version`` is only sent when set, so the editor refuses by default."""
    return command(
        backend, "update_scene", project_id=project_id, scene_id=scene_id,
        append_asset_version=True if append_asset_version else None, **fields,
    )
