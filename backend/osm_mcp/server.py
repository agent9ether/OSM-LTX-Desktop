"""The stdio MCP server: tool definitions and descriptions the agent sees."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from osm_mcp import tools
from osm_mcp.backend import OsmBackend, OsmError, connect
from osm_mcp.connection import default_data_dir

T = TypeVar("T")

# Codex's default MCP tool timeout is 60 s, so one wait call returns before that. Raise it
# with OSM_MCP_MAX_WAIT_SECONDS when the client's tool timeout is longer.
DEFAULT_MAX_WAIT_SECONDS = 50.0

Resolution = Literal["270p", "360p", "540p", "720p", "1080p", "1440p", "2160p"]
Duration = Literal[2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20]
Fps = Literal[24, 25, 48, 50]
AspectRatio = Literal["auto", "21:9", "16:9", "3:2", "4:3", "1:1", "4:5", "9:16"]
CameraMotion = Literal[
    "none", "static", "focus_shift", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down"
]
VideoModel = Literal["ltx-2.5-fast", "ltx-2.3-fast"]


def _max_wait_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("OSM_MCP_MAX_WAIT_SECONDS", "")))
    except ValueError:
        return DEFAULT_MAX_WAIT_SECONDS


def build_server(data_dir: Path | None = None) -> FastMCP:
    mcp = FastMCP(
        "osm-desktop",
        # INFO logs every request and every backend HTTP call to the client's stderr log.
        log_level="WARNING",
        instructions=(
            "Controls OSM Desktop, a local AI video and image generator, on this computer. "
            "Generation is queued: generate_video / generate_image return a job id at once. "
            "Then call wait_for_generation (repeat it while finished is false) and read the "
            "output file paths from its result. Jobs also appear in the app's own queue."
        ),
    )

    async def run(work: Callable[[OsmBackend], T]) -> T:
        def call() -> T:
            backend = connect(data_dir or default_data_dir())
            try:
                return work(backend)
            finally:
                backend.close()

        try:
            return await anyio.to_thread.run_sync(call)
        except OsmError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    async def get_status() -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Whether OSM Desktop is running, its GPU, installed and active video models, and queue counts."""
        return await run(tools.get_status)

    @mcp.tool()
    async def generate_video(  # pyright: ignore[reportUnusedFunction]
        prompt: Annotated[str, Field(description="What happens in the clip. Detailed prompts work best.")],
        image_path: Annotated[
            str | None, Field(description="Absolute path of a start image. Makes an image-to-video job.")
        ] = None,
        end_image_path: Annotated[
            str | None, Field(description="Absolute path of an end image. Needs image_path.")
        ] = None,
        model: Annotated[VideoModel | None, Field(description="Omit to use the app's active model.")] = None,
        duration: Annotated[Duration, Field(description="Seconds.")] = 5,
        resolution: Resolution = "1080p",
        aspect_ratio: Annotated[
            AspectRatio | None,
            Field(description="Omit for 16:9, or the start image's shape for image-to-video."),
        ] = None,
        fps: Fps = 24,
        seed: int | None = None,
        camera_motion: CameraMotion = "none",
    ) -> dict[str, object]:
        """Queue a video. Returns the job; follow it with wait_for_generation."""
        return await run(
            lambda backend: tools.generate_video(
                backend,
                prompt=prompt,
                image_path=image_path,
                end_image_path=end_image_path,
                model=model,
                duration=duration,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                fps=fps,
                seed=seed,
                camera_motion=camera_motion,
            )
        )

    @mcp.tool()
    async def generate_image(  # pyright: ignore[reportUnusedFunction]
        prompt: str,
        width: Annotated[int, Field(ge=256, le=2048, multiple_of=16)] = 1024,
        height: Annotated[int, Field(ge=256, le=2048, multiple_of=16)] = 1024,
        seed: int | None = None,
    ) -> dict[str, object]:
        """Queue a text-to-image job. Returns the job; follow it with wait_for_generation."""
        return await run(
            lambda backend: tools.generate_image(backend, prompt=prompt, width=width, height=height, seed=seed)
        )

    @mcp.tool()
    async def get_generation(generation_id: str) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """A job's status, progress while running, error code if it failed, and output file paths."""
        return await run(lambda backend: tools.get_generation(backend, generation_id))

    @mcp.tool()
    async def wait_for_generation(  # pyright: ignore[reportUnusedFunction]
        generation_id: str,
        timeout_seconds: Annotated[
            float, Field(ge=0, description="Capped by the server; call again if finished is false.")
        ] = 50,
    ) -> dict[str, object]:
        """Wait for a job to finish. On timeout it returns the current status; the job keeps running."""
        max_wait = _max_wait_seconds()
        return await run(
            lambda backend: tools.wait_for_generation(
                backend, generation_id, timeout_seconds=timeout_seconds, max_wait_seconds=max_wait
            )
        )

    @mcp.tool()
    async def list_generations(limit: Annotated[int, Field(ge=1, le=100)] = 10) -> list[dict[str, object]]:  # pyright: ignore[reportUnusedFunction]
        """Recent jobs: running first, then queued, then finished and failed."""
        return await run(lambda backend: tools.list_generations(backend, limit))

    @mcp.tool()
    async def cancel_generation(generation_id: str) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Cancel a queued or running job."""
        return await run(lambda backend: tools.cancel_generation(backend, generation_id))

    return mcp


def main() -> None:
    build_server().run("stdio")
