"""The stdio MCP server: tool definitions and descriptions the agent sees."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

from osm_mcp import editor, tools
from osm_mcp.backend import OsmBackend, OsmError, connect
from osm_mcp.connection import default_data_dir
from osm_mcp.tools import JsonDict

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
# OSM: Character Swap (OpenJutsu Simple mode) output sizes.
SwapResolution = Literal["480p", "576p", "736p", "768p", "1080p"]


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
            "output file paths from its result. Jobs also appear in the app's own queue. "
            "The video editor tools (list_projects, get_project, add_media, place_clip, move_clip, "
            "trim_clip, split_clip, delete_clips, undo) need the OSM Desktop window open. Times are "
            "in seconds. Read get_project for clip and asset ids before editing; an edit to a project "
            "open in the editor shows at once and is one Undo step there."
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
        audio_path: Annotated[
            str | None,
            Field(
                description=(
                    "Absolute path of a speech or music file (wav, mp3...). Makes an audio-to-video "
                    "job: the clip runs as long as the audio, keeps it as its sound, and the "
                    "picture (lips included) follows it. duration is ignored; end_image_path is "
                    "not allowed. Use it to keep a character's voice the same across clips."
                )
            ),
        ] = None,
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
                audio_path=audio_path,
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

    @mcp.tool()
    async def swap_character(  # pyright: ignore[reportUnusedFunction]
        video_path: Annotated[str, Field(description="Absolute path of the source video.")],
        character_path: Annotated[str, Field(description="Absolute path of a photo of the character.")],
        role: Annotated[
            str, Field(max_length=200, description="Optional: who the character is, e.g. 'a lioness in a purple fur coat'.")
        ] = "",
        resolution: SwapResolution = "736p",
        start_seconds: Annotated[float, Field(ge=0, description="Start of the part to swap.")] = 0,
        length_seconds: Annotated[
            float, Field(ge=0, description="Length of the part to swap (at least 2). 0 swaps the whole video.")
        ] = 0,
        keep_lip_sync: Annotated[bool, Field(description="Follow the source's mouth movement.")] = True,
        seed: int | None = None,
    ) -> dict[str, object]:
        """Replace the main person in a video with a character from a photo; the scene, camera and sound stay.
        Runs on the user's OpenJutsu app (ComfyUI + MiniMax H3), about 6-13 minutes per 6 s at 480p and longer
        at higher sizes. Returns the job; follow it with wait_for_generation."""
        return await run(
            lambda backend: tools.swap_character(
                backend,
                video_path=video_path,
                character_path=character_path,
                role=role,
                resolution=resolution,
                start_seconds=start_seconds,
                length_seconds=length_seconds,
                keep_lip_sync=keep_lip_sync,
                seed=seed,
            )
        )

    _register_editor_tools(mcp, run)
    return mcp


ProjectId = Annotated[str, Field(description="A project id from list_projects.")]
ClipId = Annotated[str, Field(description="A clip id from get_project.")]
TimelineId = Annotated[
    str | None, Field(description="Timeline to edit. Omit for the project's active timeline.")
]
Seconds = Annotated[float, Field(ge=0)]


def _register_editor_tools(mcp: FastMCP, run: Callable[[Callable[[OsmBackend], JsonDict]], Awaitable[JsonDict]]) -> None:
    """Video editor tools. The app window runs them, so OSM Desktop must be open."""

    @mcp.tool()
    async def list_projects() -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Video editor projects: id, name, timeline and asset counts, and whether each is open in the editor."""
        return await run(lambda backend: editor.command(backend, "list_projects"))

    @mcp.tool()
    async def get_project(project_id: ProjectId) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """A project's timelines (tracks by index, and every clip's id, track, start, duration, end and
        source_in in seconds) and its media assets. Read this before editing to get clip and asset ids."""
        return await run(lambda backend: editor.command(backend, "get_project", project_id=project_id))

    @mcp.tool()
    async def create_project(name: str) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Create an empty video editor project with one timeline. Returns its project_id."""
        return await run(lambda backend: editor.command(backend, "create_project", name=name))

    @mcp.tool()
    async def add_media(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        paths: Annotated[
            list[str] | None, Field(description="Absolute paths of video, image or audio files.")
        ] = None,
        generation_id: Annotated[
            str | None, Field(description="A succeeded generation; its output files are added.")
        ] = None,
        name: Annotated[str | None, Field(description="Label for the assets. Defaults to the prompt or file name.")] = None,
    ) -> dict[str, object]:
        """Copy media into a project as assets (not yet on a timeline). Returns the new asset ids; put
        them on a timeline with place_clip."""
        return await run(
            lambda backend: editor.add_media(
                backend, project_id, paths=paths, generation_id=generation_id, name=name
            )
        )

    @mcp.tool()
    async def place_clip(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        asset_id: Annotated[str, Field(description="An asset id from add_media or get_project.")],
        track_index: Annotated[
            int | None, Field(ge=0, description="Omit for the first video track (first audio track for audio).")
        ] = None,
        start_time: Annotated[
            Seconds | None, Field(description="Seconds. Omit to append after the track's last clip.")
        ] = None,
        timeline_id: TimelineId = None,
    ) -> dict[str, object]:
        """Put an asset on the timeline. A video with sound also gets a linked audio clip. Clips it lands on
        are cut, as when dropping in the editor."""
        return await run(
            lambda backend: editor.command(
                backend, "place_clip", project_id=project_id, asset_id=asset_id,
                track_index=track_index, start_time=start_time, timeline_id=timeline_id,
            )
        )

    @mcp.tool()
    async def move_clip(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        clip_id: ClipId,
        start_time: Annotated[Seconds | None, Field(description="New start in seconds. Omit to keep it.")] = None,
        track_index: Annotated[int | None, Field(ge=0, description="New track. Omit to keep it.")] = None,
        timeline_id: TimelineId = None,
    ) -> dict[str, object]:
        """Move a clip in time and/or to another track. Its linked clips move in time with it."""
        return await run(
            lambda backend: editor.command(
                backend, "move_clip", project_id=project_id, clip_id=clip_id,
                start_time=start_time, track_index=track_index, timeline_id=timeline_id,
            )
        )

    @mcp.tool()
    async def trim_clip(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        clip_id: ClipId,
        source_in: Annotated[
            Seconds | None, Field(description="Seconds into the source media where the clip begins.")
        ] = None,
        duration: Annotated[float | None, Field(gt=0, description="Clip length on the timeline, seconds.")] = None,
        timeline_id: TimelineId = None,
    ) -> dict[str, object]:
        """Choose which part of the source a clip shows. Its start on the timeline stays put; linked
        clips follow. A clip cannot run past the end of its media."""
        return await run(
            lambda backend: editor.command(
                backend, "trim_clip", project_id=project_id, clip_id=clip_id,
                source_in=source_in, duration=duration, timeline_id=timeline_id,
            )
        )

    @mcp.tool()
    async def split_clip(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        clip_id: ClipId,
        time: Annotated[float, Field(description="Timeline time in seconds, inside the clip.")],
        timeline_id: TimelineId = None,
    ) -> dict[str, object]:
        """Cut a clip (and its linked clips) in two at a timeline time. Returns the new clip ids."""
        return await run(
            lambda backend: editor.command(
                backend, "split_clip", project_id=project_id, clip_id=clip_id, time=time, timeline_id=timeline_id
            )
        )

    @mcp.tool()
    async def delete_clips(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        clip_ids: Annotated[list[str], Field(min_length=1)],
        keep_linked: Annotated[
            bool, Field(description="Keep the linked audio/video clips of the deleted clips.")
        ] = False,
        timeline_id: TimelineId = None,
    ) -> dict[str, object]:
        """Remove clips from the timeline (the media stays in the project)."""
        return await run(
            lambda backend: editor.command(
                backend, "delete_clips", project_id=project_id, clip_ids=clip_ids,
                keep_linked=keep_linked, timeline_id=timeline_id,
            )
        )

    @mcp.tool()
    async def undo(project_id: ProjectId) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Undo the last edit in a project that is open in the editor (each editor tool call is one step)."""
        return await run(lambda backend: editor.command(backend, "undo", project_id=project_id))

    _register_storyboard_tools(mcp, run)


SceneId = Annotated[str, Field(description="A scene id from get_project's scenes.")]
SceneStatus = Literal["draft", "needs-edit", "approved", "regenerate"]
SceneLength = Literal[2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20]


def _register_storyboard_tools(
    mcp: FastMCP, run: Callable[[Callable[[OsmBackend], JsonDict]], Awaitable[JsonDict]]
) -> None:
    """Storyboard tools: a project's scenes in order. get_project lists them (``scenes``)."""

    @mcp.tool()
    async def add_scene(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        title: str,
        prompt: Annotated[
            str | None, Field(description="What the camera sees: subject, action, setting, lighting, camera.")
        ] = None,
        dialog: Annotated[str | None, Field(description='Spoken lines, e.g. Eva: "Hello." Sent to the model.')] = None,
        shot_notes: Annotated[str | None, Field(description="Notes for people; not sent to the model.")] = None,
        act: Annotated[str | None, Field(description='Group label, e.g. "Act I — Setup".')] = None,
        duration: SceneLength | None = None,
        status: SceneStatus | None = None,
        after_scene_id: Annotated[str | None, Field(description="Insert after this scene. Omit to add at the end.")] = None,
    ) -> dict[str, object]:
        """Add a scene to the project's storyboard. Returns its scene_id."""
        return await run(
            lambda backend: editor.command(
                backend, "add_scene", project_id=project_id, title=title, prompt=prompt, dialog=dialog,
                shot_notes=shot_notes, act=act, duration=duration, status=status, after_scene_id=after_scene_id,
            )
        )

    @mcp.tool()
    async def update_scene(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        title: str | None = None,
        prompt: str | None = None,
        dialog: str | None = None,
        shot_notes: str | None = None,
        act: str | None = None,
        duration: SceneLength | None = None,
        status: SceneStatus | None = None,
        asset_id: Annotated[str | None, Field(description="Attach an existing project video asset as this scene's version. Existing different versions are preserved.")] = None,
        append_asset_version: Annotated[
            bool,
            Field(
                description=(
                    "With asset_id, when the scene already has another video: add the asset as its newest "
                    "version (it becomes current) instead of refusing."
                )
            ),
        ] = False,
    ) -> dict[str, object]:
        """Change a scene's text, length or review status, or attach an existing video asset. Omitted fields stay as they are."""
        return await run(
            lambda backend: editor.update_scene(
                backend, project_id, scene_id, title=title, prompt=prompt, dialog=dialog, shot_notes=shot_notes,
                act=act, duration=duration, status=status, asset_id=asset_id, append_asset_version=append_asset_version,
            )
        )

    @mcp.tool()
    async def move_scene(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        position: Annotated[int, Field(ge=1, description="New scene number, 1 = first.")],
    ) -> dict[str, object]:
        """Move a scene to another place in the storyboard."""
        return await run(
            lambda backend: editor.command(backend, "move_scene", project_id=project_id, scene_id=scene_id, position=position)
        )

    @mcp.tool()
    async def generate_scene(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        start_frame_path: Annotated[
            str | None,
            Field(
                description=(
                    "Absolute path of an image to start the version from (image-to-video), instead of "
                    "the scene's ingredients. Use a frame made at the shot's angle to hold a face."
                )
            ),
        ] = None,
    ) -> dict[str, object]:
        """Queue a new version of a scene from its prompt and dialog, at the storyboard's resolution and
        aspect ratio. When it finishes it becomes the scene's current version on its own; follow it with
        wait_for_generation(generation_id), then get_project."""
        return await run(
            lambda backend: editor.generate_scene(backend, project_id, scene_id, start_frame_path=start_frame_path)
        )

    @mcp.tool()
    async def swap_scene_character(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        ingredient_id: Annotated[
            str, Field(description="A character ingredient linked to the scene, with a main image (get_project).")
        ],
    ) -> dict[str, object]:
        """Replace the main person in the scene's current version with a character ingredient, through the
        user's OpenJutsu app. The result becomes the scene's next version on its own; follow it with
        wait_for_generation(generation_id), then get_project. Takes several minutes."""
        return await run(
            lambda backend: editor.command(
                backend, "swap_scene_character", project_id=project_id, scene_id=scene_id, ingredient_id=ingredient_id
            )
        )

    @mcp.tool()
    async def set_scene_version(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        version: Annotated[int, Field(ge=1, description="Version number, 1 = the first generated.")],
    ) -> dict[str, object]:
        """Choose which generated version of a scene is current (used by Play Project and the timeline)."""
        return await run(
            lambda backend: editor.command(
                backend, "set_scene_version", project_id=project_id, scene_id=scene_id, version=version
            )
        )

    @mcp.tool()
    async def storyboard_to_timeline(project_id: ProjectId) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Lay every scene's current version out, in scene order, as a new timeline named "Storyboard cut".
        Existing timelines are not changed. Scenes without a version are skipped and listed."""
        return await run(lambda backend: editor.command(backend, "storyboard_to_timeline", project_id=project_id))

    _register_ingredient_tools(mcp, run)
    _register_review_tools(mcp, run)


IngredientId = Annotated[str, Field(description="An ingredient id from get_project's ingredients.")]
IngredientType = Literal["character", "prop", "wardrobe", "location", "vehicle", "style"]
ImagePaths = Annotated[list[str], Field(description="Absolute paths of reference images (png, jpg, webp).")]


def _register_ingredient_tools(
    mcp: FastMCP, run: Callable[[Callable[[OsmBackend], JsonDict]], Awaitable[JsonDict]]
) -> None:
    """Ingredients: reusable characters, props, wardrobe, locations, vehicles and styles of a project.
    get_project lists them (``ingredients``)."""

    @mcp.tool()
    async def add_ingredient(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        type: IngredientType,
        name: str,
        prompt_snippet: Annotated[
            str | None,
            Field(description="How it looks, in prompt words. Added to the prompt of every scene it is linked to."),
        ] = None,
        description: Annotated[str | None, Field(description="For people; not sent to the model.")] = None,
        tags: list[str] | None = None,
        notes: str | None = None,
        strength: Annotated[float | None, Field(ge=0, le=2, description="Ingredients LoRA strength (for later).")] = None,
        image_paths: Annotated[list[str] | None, Field(description="Reference images to copy into the project.")] = None,
    ) -> dict[str, object]:
        """Create an ingredient. Returns its ingredient_id."""
        return await run(
            lambda backend: editor.command(
                backend, "add_ingredient", project_id=project_id, type=type, name=name, prompt_snippet=prompt_snippet,
                description=description, tags=tags, notes=notes, strength=strength, image_paths=image_paths,
            )
        )

    @mcp.tool()
    async def update_ingredient(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        ingredient_id: IngredientId,
        name: str | None = None,
        type: IngredientType | None = None,
        prompt_snippet: str | None = None,
        description: str | None = None,
        tags: Annotated[list[str] | None, Field(description="Replaces all tags.")] = None,
        notes: str | None = None,
        strength: Annotated[float | None, Field(ge=0, le=2)] = None,
    ) -> dict[str, object]:
        """Change an ingredient. Omitted fields stay as they are."""
        return await run(
            lambda backend: editor.command(
                backend, "update_ingredient", project_id=project_id, ingredient_id=ingredient_id, name=name, type=type,
                prompt_snippet=prompt_snippet, description=description, tags=tags, notes=notes, strength=strength,
            )
        )

    @mcp.tool()
    async def add_ingredient_images(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId, ingredient_id: IngredientId, image_paths: ImagePaths
    ) -> dict[str, object]:
        """Add reference images to an ingredient (copied into the project). The first image is its main one."""
        return await run(
            lambda backend: editor.command(
                backend, "add_ingredient_images", project_id=project_id, ingredient_id=ingredient_id, image_paths=image_paths
            )
        )

    @mcp.tool()
    async def link_ingredient(project_id: ProjectId, scene_id: SceneId, ingredient_id: IngredientId) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Use an ingredient in a scene: its prompt snippet is added to the scene's prompt when generating."""
        return await run(
            lambda backend: editor.command(
                backend, "link_ingredient", project_id=project_id, scene_id=scene_id, ingredient_id=ingredient_id
            )
        )

    @mcp.tool()
    async def unlink_ingredient(project_id: ProjectId, scene_id: SceneId, ingredient_id: IngredientId) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        """Stop using an ingredient in a scene."""
        return await run(
            lambda backend: editor.command(
                backend, "unlink_ingredient", project_id=project_id, scene_id=scene_id, ingredient_id=ingredient_id
            )
        )

    @mcp.tool()
    async def set_scene_start_frame(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        ingredient_id: Annotated[
            str | None, Field(description="Start from this ingredient's main image. Omit for text-to-video.")
        ] = None,
    ) -> dict[str, object]:
        """Make a scene start from an ingredient's main image (image-to-video), linking it if needed; or
        clear it to generate from text only."""
        return await run(
            lambda backend: editor.command(
                backend, "set_scene_start_frame", project_id=project_id, scene_id=scene_id, ingredient_id=ingredient_id
            )
        )



Verdict = Literal["draft", "in-review", "approved", "rejected"]
Transition = Literal["cut", "dissolve", "fade-black", "fade-white"]


def _register_review_tools(
    mcp: FastMCP, run: Callable[[Callable[[OsmBackend], JsonDict]], Awaitable[JsonDict]]
) -> None:
    """Review: comments, version verdicts and transitions of storyboard scenes. get_project lists each
    scene's comments, version_reviews, transition, start/end in the cut and recent_history."""

    @mcp.tool()
    async def add_scene_comment(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        text: str,
        at: Annotated[
            float | None, Field(ge=0, description="Seconds into the scene's current version the note is about.")
        ] = None,
        author: Annotated[str | None, Field(description='Shown as the author. Defaults to "Agent".')] = None,
    ) -> dict[str, object]:
        """Leave a review note on a scene. Returns its comment_id."""
        return await run(
            lambda backend: editor.command(
                backend, "add_scene_comment", project_id=project_id, scene_id=scene_id, text=text, at=at, author=author
            )
        )

    @mcp.tool()
    async def resolve_scene_comment(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        comment_id: str,
        resolved: Annotated[bool, Field(description="False reopens the comment.")] = True,
    ) -> dict[str, object]:
        """Mark a scene comment resolved (or reopen it)."""
        return await run(
            lambda backend: editor.command(
                backend, "resolve_scene_comment", project_id=project_id, scene_id=scene_id,
                comment_id=comment_id, resolved=resolved,
            )
        )

    @mcp.tool()
    async def set_version_verdict(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        version: Annotated[int, Field(ge=1, description="Version number, 1 = the first generated.")],
        verdict: Verdict,
        note: Annotated[str | None, Field(description="What changed or what is wrong. Omit to keep the note.")] = None,
    ) -> dict[str, object]:
        """Record a review verdict on one version of a scene (it does not change which version is current)."""
        return await run(
            lambda backend: editor.command(
                backend, "set_version_verdict", project_id=project_id, scene_id=scene_id,
                version=version, verdict=verdict, note=note,
            )
        )

    @mcp.tool()
    async def set_scene_transition(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        scene_id: SceneId,
        transition: Annotated[
            Transition, Field(description="How the scene starts after the previous one; on scene 1 a fade fades in.")
        ],
    ) -> dict[str, object]:
        """Set how a scene starts. storyboard_to_timeline applies it to the timeline clips."""
        return await run(
            lambda backend: editor.command(
                backend, "set_scene_transition", project_id=project_id, scene_id=scene_id, transition=transition
            )
        )

    @mcp.tool()
    async def set_storyboard_settings(  # pyright: ignore[reportUnusedFunction]
        project_id: ProjectId,
        aspect_ratio: Annotated[
            Literal["16:9", "21:9", "4:3", "1:1", "9:16"] | None, Field(description="9:16 is vertical. Omit to keep.")
        ] = None,
        resolution: Annotated[Literal["360p", "540p", "720p", "1080p"] | None, Field(description="Omit to keep.")] = None,
        fps: Annotated[Literal[24, 25, 48, 50] | None, Field(description="Omit to keep.")] = None,
        fade_out: Annotated[
            bool | None, Field(description="Fade the last scene to black in storyboard_to_timeline. Omit to keep.")
        ] = None,
    ) -> dict[str, object]:
        """Change the project's storyboard settings, which generate_scene renders every scene with.

        Only the fields given change. Returns the settings afterwards; get_project shows them too.
        Scenes already rendered keep their shape until generated again.
        """
        return await run(
            lambda backend: editor.set_storyboard_settings(
                backend, project_id, aspect_ratio=aspect_ratio, resolution=resolution, fps=fps, fade_out=fade_out
            )
        )

def main() -> None:
    build_server().run("stdio")
