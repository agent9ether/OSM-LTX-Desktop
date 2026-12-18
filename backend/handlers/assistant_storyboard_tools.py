"""OSM: the assistant's storyboard tools. Fill a project's scenes with Gen Space videos and images.

Editor projects live in the app window, so each tool runs editor commands there through the editor
bridge (the same commands the OSM MCP server uses). The storyboard has no undo of its own, so each
storyboard change here saves a snapshot first (StoryboardUndo) that undo_storyboard_change puts back.
Timeline edits use the editor's own Undo. Nothing here deletes Gen Space files.
"""

from __future__ import annotations

import ntpath
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal, cast

from pydantic import Field, JsonValue
from pydantic_ai import ModelRetry, RunContext

from _routes._errors import HTTPError
from api_types import Asset, EditorOp
from handlers.assistant_image_tools import check_image_asset
from handlers.assistant_tools import AssistantDeps, JobNumber, _job_cap_message, tools  # pyright: ignore[reportPrivateUsage]

JsonDict = dict[str, JsonValue]
ProjectId = Annotated[str, Field(description="A project id from list_projects.")]
SceneId = Annotated[str, Field(description="A scene id from get_project's scenes.")]
SceneStatus = Literal["draft", "needs-edit", "approved", "regenerate"]
SceneLength = Literal[2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20]
TimelineId = Annotated[str | None, Field(description="Omit for the active timeline.")]
EpisodeId = Annotated[str | None, Field(description="An episode id from get_project's episodes.")]
MediaKind = Literal["video", "image", "audio"]
# The window is closed or busy: retrying the same call cannot help, so the model is told to stop.
_UNREACHABLE = ("EDITOR_NOT_CONNECTED", "EDITOR_TIMEOUT")


class EditorUnavailable(Exception):
    """The app window cannot run editor commands; carries the message for the model."""


async def _editor(deps: AssistantDeps, op: EditorOp, **args: JsonValue) -> JsonDict:
    """Run one editor command. A command the editor refuses (a wrong ID, a scene still generating) goes
    back to the model as a retry with the editor's own message."""
    if deps.editor is None:
        raise EditorUnavailable("The storyboard cannot be reached from here. Tell the user to use the OSM Desktop window.")
    try:
        return await deps.editor(op, {key: value for key, value in args.items() if value is not None})
    except HTTPError as exc:
        if exc.code in _UNREACHABLE:
            raise EditorUnavailable(f"{exc.detail} Do not retry; tell the user.") from exc
        raise ModelRetry(f"The editor refused {op}: {exc.detail}") from exc


async def _run(deps: AssistantDeps, op: EditorOp, **args: JsonValue) -> JsonDict:
    try:
        return await _editor(deps, op, **args)
    except EditorUnavailable as exc:
        return {"error": str(exc)}


def _gen_space_asset(deps: AssistantDeps, asset_id: str, kinds: tuple[MediaKind, ...]) -> Asset:
    try:
        asset = deps.assets.get_asset(asset_id)
    except HTTPError as exc:
        if exc.status_code != 404:
            raise
        raise ModelRetry(f"Asset {asset_id} is not in Gen Space or the project's assets (or was deleted). "
                         "Use list_assets or get_project to find it.") from exc
    _check_kind(asset_id, asset.metadata.mediaType, kinds)
    return asset


def _check_kind(asset_id: str, found: object, kinds: tuple[MediaKind, ...]) -> None:
    if found not in kinds:
        wanted = " or ".join(kinds)
        raise ModelRetry(f"Asset {asset_id} is {'an' if found in ('audio', 'image') else 'a'} {found}: it must be {'an' if wanted[0] in 'aeiou' else 'a'} {wanted} asset.")


def _without_paths(value: JsonValue) -> JsonValue:
    """File paths stay out of the chat: they cost context and say nothing the IDs do not."""
    if isinstance(value, dict):
        out: JsonDict = {}
        for key, item in value.items():
            if key == "current_video":
                out["has_video"] = item is not None
            elif "path" not in key.lower():
                out[key] = _without_paths(item)
        return out
    if isinstance(value, list):
        return [_without_paths(item) for item in value]
    return value


def _project_assets(project: JsonDict) -> list[JsonDict]:
    assets = project.get("assets")
    return [cast(JsonDict, item) for item in assets if isinstance(item, dict)] if isinstance(assets, list) else []


async def _project_asset(deps: AssistantDeps, project_id: str, asset_id: str, kinds: tuple[MediaKind, ...]) -> str:
    """A project asset ID for ``asset_id``: one of the project's own assets, or a Gen Space asset imported
    once (the editor keeps the file name when copying, so a second import is found by name)."""
    project = await _editor(deps, "get_project", project_id=project_id)
    assets = _project_assets(project)
    own = next((item for item in assets if item.get("id") == asset_id), None)
    if own is not None:
        _check_kind(asset_id, own.get("type"), kinds)
        return asset_id
    source = _gen_space_asset(deps, asset_id, kinds)
    kind = source.metadata.mediaType
    name = ntpath.basename(source.path).lower()
    for item in assets:
        path = item.get("path")
        if item.get("type") == kind and isinstance(path, str) and ntpath.basename(path).lower() == name:
            return str(item["id"])
    imported = _project_assets(await _editor(deps, "add_media", project_id=project_id, paths=[source.path]))
    if not imported:
        raise ModelRetry("The editor did not import the file. Tell the user.")
    return str(imported[0]["id"])


def _story(snapshot: JsonDict) -> tuple[JsonValue, JsonValue, JsonValue]:
    """The part of a snapshot a person edits: scenes, ingredients and episodes."""
    inner = snapshot.get("snapshot")
    body = cast(JsonDict, inner) if isinstance(inner, dict) else {}
    return body.get("scenes"), body.get("ingredients"), body.get("episodes")


async def _undoable(deps: AssistantDeps, project_id: str, change: Callable[[], Awaitable[JsonDict]]) -> JsonDict:
    """Run a storyboard change, saving the storyboard from before and after it for undo_storyboard_change."""
    try:
        before = await _editor(deps, "storyboard_snapshot", project_id=project_id)
        result = await change()
        after = await _editor(deps, "storyboard_snapshot", project_id=project_id)
    except EditorUnavailable as exc:
        return {"error": str(exc)}
    deps.storyboard_undo.push(project_id, before, after)
    return result


@tools.tool
async def list_projects(ctx: RunContext[AssistantDeps]) -> JsonDict:
    """List the user's video editor projects (their storyboards). Use get_project for one project's scenes."""
    return cast(JsonDict, _without_paths(await _run(ctx.deps, "list_projects")))


@tools.tool
async def get_project(ctx: RunContext[AssistantDeps], project_id: ProjectId, include_timelines: Annotated[
    bool, Field(description="Also list the timelines and their clips, for place_clip and delete_clips.")] = False) -> JsonDict:
    """Read a project's storyboard: scenes in order (IDs, text, versions, whether each has a video), its
    ingredients and its project assets."""
    project = await _run(ctx.deps, "get_project", project_id=project_id)
    if not include_timelines:
        project.pop("timelines", None)
    return cast(JsonDict, _without_paths(project))


@tools.tool
async def put_in_scene(ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId, asset_id: Annotated[
    str, Field(description="A video asset ID from Gen Space (such as a finished job's output) or from get_project's assets.")]) -> JsonDict:
    """Put a video into a scene as its newest, current version. Earlier versions are kept."""
    deps = ctx.deps

    async def change() -> JsonDict:
        project_asset = await _project_asset(deps, project_id, asset_id, ("video",))
        result = await _editor(deps, "update_scene", project_id=project_id, scene_id=scene_id,
                               asset_id=project_asset, append_asset_version=True)
        return {**result, "project_asset_id": project_asset}

    return await _undoable(deps, project_id, change)


@tools.tool
async def set_scene_start_frame(ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId, image_asset_id: Annotated[
    str, Field(description="A Gen Space image asset ID to start the scene from (image-to-video).")]) -> JsonDict:
    """Make a scene start from a Gen Space image. The image is added to the project as an ingredient."""
    deps = ctx.deps
    try:
        check_image_asset(deps, image_asset_id)
    except ModelRetry as exc:
        raise ModelRetry(f"{exc.message} A start frame must be an image.") from exc
    image = deps.assets.get_asset(image_asset_id)
    stem = ntpath.splitext(ntpath.basename(image.path))[0]

    async def change() -> JsonDict:
        added = await _editor(deps, "add_ingredient", project_id=project_id, type="location",
                              name=f"Start frame: {stem}", image_paths=[image.path])
        result = await _editor(deps, "set_scene_start_frame", project_id=project_id, scene_id=scene_id,
                               ingredient_id=added["ingredient_id"])
        return {"scene_id": scene_id, **result}

    return await _undoable(deps, project_id, change)


@tools.tool
async def add_scene(
    ctx: RunContext[AssistantDeps], project_id: ProjectId, title: str,
    prompt: Annotated[str | None, Field(description="What the camera sees: subject, action, setting, lighting, camera.")] = None,
    dialog: Annotated[str | None, Field(description='Spoken lines, e.g. Eva: "Hello."')] = None,
    shot_notes: Annotated[str | None, Field(description="Notes for people; not sent to the model.")] = None,
    act: Annotated[str | None, Field(description='Group label, e.g. "Act I".')] = None,
    duration: SceneLength | None = None,
    after_scene_id: Annotated[str | None, Field(description="Insert after this scene. Omit to add at the end (of the episode, with episode_id).")] = None,
    episode_id: EpisodeId = None,
) -> JsonDict:
    """Add a scene to a project's storyboard, optionally in an episode. Returns its scene_id."""
    return await _undoable(ctx.deps, project_id, lambda: _editor(
        ctx.deps, "add_scene", project_id=project_id, title=title, prompt=prompt, dialog=dialog,
        shot_notes=shot_notes, act=act, duration=duration, after_scene_id=after_scene_id, episode_id=episode_id))


@tools.tool
async def update_scene(
    ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId,
    title: str | None = None, prompt: str | None = None, dialog: str | None = None, shot_notes: str | None = None,
    act: str | None = None, duration: SceneLength | None = None, status: SceneStatus | None = None,
    episode_id: Annotated[str | None, Field(description='Move the scene to this episode, or "none" to take it out of its episode.')] = None,
) -> JsonDict:
    """Change a scene's text, length, review status or episode. Fields left out stay as they are."""
    episode = "" if episode_id == "none" else episode_id
    return await _undoable(ctx.deps, project_id, lambda: _editor(
        ctx.deps, "update_scene", project_id=project_id, scene_id=scene_id, title=title, prompt=prompt,
        dialog=dialog, shot_notes=shot_notes, act=act, duration=duration, status=status, episode_id=episode))


@tools.tool
async def set_scene_version(ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId,
                            version: Annotated[int, Field(ge=1, description="Version number, 1 = the first.")]) -> JsonDict:
    """Choose which version of a scene is current (used by Play Project and the timeline)."""
    return await _undoable(ctx.deps, project_id, lambda: _editor(
        ctx.deps, "set_scene_version", project_id=project_id, scene_id=scene_id, version=version))


@tools.tool
async def generate_scene(
    ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId, job_number: JobNumber,
    start_image_asset_id: Annotated[str | None, Field(description="A Gen Space image to start from, instead of the scene's ingredients.")] = None,
) -> JsonDict:
    """Queue a new version of a scene from its prompt and dialog, at the storyboard's settings. It becomes the
    scene's current version when it finishes; wait_for_generation(generation_id) follows it."""
    deps = ctx.deps
    if job_number > deps.job_limit:
        raise ModelRetry(_job_cap_message(deps.job_limit))
    job_key = str(job_number)
    if (queued := deps.run.jobs.get(job_key)) is not None:
        return {"scene_id": scene_id, "generation_id": queued}
    start = _gen_space_asset(deps, start_image_asset_id, ("image",)).path if start_image_asset_id else None
    result = await _run(deps, "generate_scene", project_id=project_id, scene_id=scene_id, start_frame_path=start)
    generation_id = result.get("generation_id")
    if isinstance(generation_id, str):
        deps.run.add_job(job_key, generation_id)
        deps.save()
    return result


@tools.tool
async def storyboard_to_timeline(ctx: RunContext[AssistantDeps], project_id: ProjectId, episode_id: Annotated[
    str | None, Field(description="Only this episode's scenes, in a timeline named after it. Omit for every scene.")] = None) -> JsonDict:
    """Lay every scene's current version out, in order, as a new timeline named "Storyboard cut".
    Existing timelines are not changed; scenes without a version are skipped and listed."""
    return await _run(ctx.deps, "storyboard_to_timeline", project_id=project_id, episode_id=episode_id)


@tools.tool
async def add_episode(ctx: RunContext[AssistantDeps], project_id: ProjectId, title: Annotated[
    str | None, Field(description='Omit for "Episode N".')] = None) -> JsonDict:
    """Add an episode at the end of a series project. Put scenes in it with add_scene or update_scene episode_id."""
    return await _undoable(ctx.deps, project_id, lambda: _editor(ctx.deps, "add_episode", project_id=project_id, title=title))


@tools.tool
async def delete_scene(ctx: RunContext[AssistantDeps], project_id: ProjectId, scene_id: SceneId) -> JsonDict:
    """Remove a scene from the storyboard, only when the user asks. Its videos stay in the project's assets;
    undo_storyboard_change brings the scene back."""
    return await _undoable(ctx.deps, project_id, lambda: _editor(ctx.deps, "delete_scene", project_id=project_id, scene_id=scene_id))


@tools.tool
async def undo_storyboard_change(ctx: RunContext[AssistantDeps], project_id: ProjectId, discard_later_changes: Annotated[
    bool, Field(description="Undo even though the storyboard changed since. Only after the user agrees.")] = False) -> JsonDict:
    """Reverse the last storyboard change the assistant made in this project (one step per call)."""
    deps = ctx.deps
    step = deps.storyboard_undo.peek(project_id)
    if step is None:
        return {"error": "There is no assistant storyboard change to undo in this project."}
    before, after = step
    try:
        current = await _editor(deps, "storyboard_snapshot", project_id=project_id)
        if _story(current) != _story(after) and not discard_later_changes:
            return {"error": "The storyboard changed since the assistant's last change. Undoing it would also "
                             "discard those later changes. Ask the user before passing discard_later_changes."}
        await _editor(deps, "restore_storyboard", project_id=project_id, snapshot=before.get("snapshot"))
    except EditorUnavailable as exc:
        return {"error": str(exc)}
    return {"undone": True, "steps_left": deps.storyboard_undo.pop(project_id)}


@tools.tool
async def place_clip(
    ctx: RunContext[AssistantDeps], project_id: ProjectId,
    asset_id: Annotated[str, Field(description="A video, image or audio asset ID from Gen Space or from get_project's assets.")],
    track_index: Annotated[int | None, Field(ge=0, description="Omit for the first video track (first audio track for audio).")] = None,
    start_time: Annotated[float | None, Field(ge=0, description="Seconds. Omit to append after the track's last clip.")] = None,
    timeline_id: TimelineId = None,
) -> JsonDict:
    """Put an asset on the timeline. Clips it lands on are cut, as when dropping in the editor."""
    deps = ctx.deps
    try:
        project_asset = await _project_asset(deps, project_id, asset_id, ("video", "image", "audio"))
        return await _editor(deps, "place_clip", project_id=project_id, asset_id=project_asset,
                             track_index=track_index, start_time=start_time, timeline_id=timeline_id)
    except EditorUnavailable as exc:
        return {"error": str(exc)}


@tools.tool
async def delete_clips(
    ctx: RunContext[AssistantDeps], project_id: ProjectId,
    clip_ids: Annotated[list[str], Field(min_length=1, description="Clip IDs from get_project with include_timelines.")],
    keep_linked: Annotated[bool, Field(description="Keep the linked audio/video clips of the deleted clips.")] = False,
    timeline_id: TimelineId = None,
) -> JsonDict:
    """Remove clips from the timeline, only when the user asks. The media stays in the project;
    undo_timeline_edit brings them back while the project is open in the editor."""
    return await _run(ctx.deps, "delete_clips", project_id=project_id, clip_ids=cast(list[JsonValue], clip_ids),
                      keep_linked=keep_linked, timeline_id=timeline_id)


@tools.tool
async def undo_timeline_edit(ctx: RunContext[AssistantDeps], project_id: ProjectId) -> JsonDict:
    """Undo the last timeline edit (place_clip, delete_clips, storyboard_to_timeline or the user's own) in a
    project open in the editor. Storyboard changes use undo_storyboard_change instead."""
    return await _run(ctx.deps, "undo", project_id=project_id)
