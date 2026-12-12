"""What each MCP tool does, against the backend's queued generation API.

Kept apart from the MCP wiring so tests can call it against the real FastAPI app. The
bridge never imports ``api_types``: that pulls in torch and takes seconds to load.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

from osm_mcp.backend import OsmBackend, OsmError

JsonDict = dict[str, object]

FINISHED_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
OFFERING_IDS = ("ltx-2.5-fast", "ltx-2.3-fast")
POLL_SECONDS = 1.0


def _as_dict(value: object, what: str) -> JsonDict:
    if not isinstance(value, dict):
        raise OsmError(f"OSM Desktop sent an unexpected {what} response.")
    return cast(JsonDict, value)


def _as_list(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _dicts(value: object) -> list[JsonDict]:
    return [cast(JsonDict, item) for item in _as_list(value) if isinstance(item, dict)]


def default_video_model(backend: OsmBackend) -> str:
    """The offering the app's own Home screen would pick: the active one if downloaded."""
    specs = _as_dict(backend.get("/api/generate/models-specs"), "model specs")
    downloaded = [str(item.get("model")) for item in _dicts(specs.get("downloaded_local_models"))]
    active = specs.get("active_offering")
    if isinstance(active, str) and active in downloaded:
        return active
    if downloaded:
        return downloaded[0]
    raise OsmError(
        "No local video model is installed in OSM Desktop. Install one in the app, or pass "
        f"model= one of {', '.join(OFFERING_IDS)} to use the LTX API."
    )


def get_status(backend: OsmBackend) -> JsonDict:
    health = _as_dict(backend.get("/health"), "health")
    gpu = health.get("gpu_info")
    gpu_info = cast(JsonDict, gpu) if isinstance(gpu, dict) else {}
    specs = _as_dict(backend.get("/api/generate/models-specs"), "model specs")
    queue = _as_dict(backend.get("/api/generation-queue"), "queue")
    return {
        "running": True,
        "gpu": gpu_info.get("name"),
        "vram_mb": gpu_info.get("vram"),
        "vram_used_mb": gpu_info.get("vramUsed"),
        "active_video_model": specs.get("active_offering"),
        "installed_video_models": [
            item.get("model") for item in _dicts(specs.get("downloaded_local_models"))
        ],
        "queue": {name: len(_as_list(queue.get(name))) for name in ("active", "queued", "done", "failed")},
    }


def _existing_file(path: str, label: str) -> str:
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise OsmError(f"{label} {path!r} does not exist or is not a file. Nothing was queued.")
    return str(resolved.resolve())


def _import_asset(backend: OsmBackend, path: str) -> str:
    asset = _as_dict(backend.post("/api/assets", {"path": path}), "asset")
    asset_id = asset.get("id")
    if not isinstance(asset_id, str):
        raise OsmError(f"OSM Desktop did not return an id for the imported file {path!r}.")
    return asset_id


def generate_video(
    backend: OsmBackend,
    *,
    prompt: str,
    image_path: str | None = None,
    end_image_path: str | None = None,
    model: str | None = None,
    duration: int = 5,
    resolution: str = "1080p",
    aspect_ratio: str | None = None,
    fps: int = 24,
    seed: int | None = None,
    camera_motion: str = "none",
    audio_path: str | None = None,
) -> JsonDict:
    if end_image_path is not None and image_path is None:
        raise OsmError("end_image_path needs image_path too. Nothing was queued.")
    if audio_path is not None and end_image_path is not None:
        raise OsmError("audio_path cannot be combined with end_image_path. Nothing was queued.")
    # Check every file before touching the backend, so a typo queues nothing.
    start = _existing_file(image_path, "image_path") if image_path is not None else None
    end = _existing_file(end_image_path, "end_image_path") if end_image_path is not None else None
    audio = _existing_file(audio_path, "audio_path") if audio_path is not None else None
    if audio is not None:
        return _generate_audio_to_video(
            backend,
            prompt=prompt,
            audio=audio,
            start=start,
            model=model,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            fps=fps,
            seed=seed,
            camera_motion=camera_motion,
        )
    params: JsonDict = {
        "prompt": prompt,
        "model": model or default_video_model(backend),
        "duration": duration,
        "resolution": resolution,
        "fps": fps,
        "cameraMotion": camera_motion,
    }
    if seed is not None:
        params["seed"] = seed
    if start is None:
        if not prompt.strip():
            raise OsmError("A text-to-video prompt cannot be empty. Nothing was queued.")
        params["aspectRatio"] = aspect_ratio or "16:9"
        created = backend.post("/api/generations/text-to-video", {"params": params})
    else:
        params["aspectRatio"] = aspect_ratio or "auto"
        inputs: JsonDict = {"startFrame": {"assetId": _import_asset(backend, start)}}
        if end is not None:
            inputs["endFrame"] = {"assetId": _import_asset(backend, end)}
        created = backend.post("/api/generations/image-to-video", {"params": params, "inputs": inputs})
    return summarize(_as_dict(created, "generation"))


def _generate_audio_to_video(
    backend: OsmBackend,
    *,
    prompt: str,
    audio: str,
    start: str | None,
    model: str | None,
    resolution: str,
    aspect_ratio: str | None,
    fps: int,
    seed: int | None,
    camera_motion: str,
) -> JsonDict:
    """OSM: audio-to-video. The clip runs as long as the audio and the picture follows it, so
    a line made with a fixed voice keeps that voice and gets matching lips."""
    if start is None and not prompt.strip():
        raise OsmError("An audio-to-video job needs a prompt or an image_path. Nothing was queued.")
    params: JsonDict = {
        "prompt": prompt,
        "model": model or default_video_model(backend),
        "resolution": resolution,
        "fps": fps,
        "cameraMotion": camera_motion,
        "aspectRatio": aspect_ratio or ("16:9" if start is None else "auto"),
    }
    if seed is not None:
        params["seed"] = seed
    inputs: JsonDict = {"audio": {"assetId": _import_asset(backend, audio)}}
    if start is not None:
        inputs["startFrame"] = {"assetId": _import_asset(backend, start)}
    created = backend.post("/api/generations/audio-to-video", {"params": params, "inputs": inputs})
    return summarize(_as_dict(created, "generation"))


def swap_character(
    backend: OsmBackend,
    *,
    video_path: str,
    character_path: str,
    role: str = "",
    resolution: str = "736p",
    start_seconds: float = 0,
    length_seconds: float = 0,
    keep_lip_sync: bool = True,
    seed: int | None = None,
) -> JsonDict:
    """OSM: Character Swap on the user's OpenJutsu app. The main person of the video becomes the character."""
    video = _existing_file(video_path, "video_path")
    character = _existing_file(character_path, "character_path")
    status = _as_dict(backend.get("/api/openjutsu/status"), "OpenJutsu status")
    if status.get("reachable") is not True:
        raise OsmError(f"Character Swap needs OpenJutsu: {status.get('error') or 'it is not reachable'}. Nothing was queued.")
    params: JsonDict = {
        "role": role,
        "resolution": resolution,
        "startSeconds": start_seconds,
        "lengthSeconds": length_seconds,
        "keepLipSync": keep_lip_sync,
    }
    if seed is not None:
        params["seed"] = seed
    inputs: JsonDict = {
        "video": {"assetId": _import_asset(backend, video)},
        "character": {"assetId": _import_asset(backend, character)},
    }
    created = backend.post("/api/generations/character-swap", {"params": params, "inputs": inputs})
    return summarize(_as_dict(created, "generation"))


def generate_image(
    backend: OsmBackend,
    *,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
) -> JsonDict:
    params: JsonDict = {"prompt": prompt, "width": width, "height": height}
    if seed is not None:
        params["seed"] = seed
    created = backend.post("/api/generations/text-to-image", {"params": params})
    return summarize(_as_dict(created, "generation"))


def summarize(generation: JsonDict, progress: JsonDict | None = None) -> JsonDict:
    spec = generation.get("spec")
    params = cast(JsonDict, spec).get("params") if isinstance(spec, dict) else None
    prompt = cast(JsonDict, params).get("prompt") if isinstance(params, dict) else None
    summary: JsonDict = {
        "id": generation.get("id"),
        "feature": generation.get("feature"),
        "status": generation.get("status"),
        "error_code": generation.get("error_code"),
        "prompt": prompt,
        "outputs": [
            {"path": output.get("path"), "media_kind": output.get("media_kind")}
            for output in _dicts(generation.get("outputs"))
        ],
    }
    if progress is not None:
        summary["progress"] = progress
    return summary


def _live_progress(backend: OsmBackend, generation_id: str) -> JsonDict | None:
    queue = _as_dict(backend.get("/api/generation-queue"), "queue")
    for entry in _dicts(queue.get("active")):
        generation = entry.get("generation")
        if isinstance(generation, dict) and cast(JsonDict, generation).get("id") == generation_id:
            progress = entry.get("progress")
            return cast(JsonDict, progress) if isinstance(progress, dict) else None
    return None


def _fetch(backend: OsmBackend, generation_id: str) -> JsonDict:
    try:
        return _as_dict(backend.get(f"/api/generations/{generation_id}"), "generation")
    except OsmError as exc:
        if "GENERATION_NOT_FOUND" in str(exc):
            raise OsmError(f"No generation with id {generation_id!r}.") from exc
        raise


def get_generation(backend: OsmBackend, generation_id: str) -> JsonDict:
    generation = _fetch(backend, generation_id)
    progress = _live_progress(backend, generation_id) if generation.get("status") == "running" else None
    return summarize(generation, progress)


def wait_for_generation(
    backend: OsmBackend,
    generation_id: str,
    *,
    timeout_seconds: float,
    max_wait_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> JsonDict:
    """Wait until the job finishes or the wait runs out. Never cancels the job.

    The wait is capped so a call returns before the MCP client's own tool timeout.
    """
    limit = max(0.0, min(timeout_seconds, max_wait_seconds))
    started = clock()
    while True:
        result = get_generation(backend, generation_id)
        waited = clock() - started
        if result.get("status") in FINISHED_STATUSES:
            return {**result, "finished": True, "waited_seconds": round(waited, 1)}
        if waited >= limit:
            return {
                **result,
                "finished": False,
                "waited_seconds": round(waited, 1),
                "note": "Still running. Call wait_for_generation again to keep waiting.",
            }
        sleep(min(POLL_SECONDS, limit - waited))


def list_generations(backend: OsmBackend, limit: int = 10) -> list[JsonDict]:
    """Running first, then queued, then the most recent finished and failed jobs."""
    queue = _as_dict(backend.get("/api/generation-queue"), "queue")
    rows: list[JsonDict] = []
    for name in ("active", "queued", "done", "failed"):
        for entry in _dicts(queue.get(name)):
            generation = entry.get("generation")
            if isinstance(generation, dict):
                progress = entry.get("progress")
                rows.append(
                    summarize(
                        cast(JsonDict, generation),
                        cast(JsonDict, progress) if isinstance(progress, dict) else None,
                    )
                )
    return rows[: max(1, limit)]


def cancel_generation(backend: OsmBackend, generation_id: str) -> JsonDict:
    try:
        cancelled = backend.post(f"/api/generations/{generation_id}/cancel")
    except OsmError as exc:
        if "GENERATION_NOT_FOUND" in str(exc):
            raise OsmError(f"No generation with id {generation_id!r}.") from exc
        raise
    return summarize(_as_dict(cancelled, "generation"))
