"""OpenJutsu service protocol: character swap jobs on a local OpenJutsu app.

OpenJutsu (https://github.com/D3voz/openjutsu) is a Next.js app over a ComfyUI
workflow that swaps the main person of a video for a character from one photo.
OSM sends it the job, follows it and downloads the finished video. OpenJutsu,
ComfyUI and MiniMax H3 do the swap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

OpenJutsuJobStatus = Literal["queued", "running", "succeeded", "failed", "canceled", "expired"]
TERMINAL_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "canceled", "expired"})


class OpenJutsuError(Exception):
    """OpenJutsu refused a request or could not be reached. The message is fit to show."""


@dataclass(frozen=True)
class OpenJutsuJob:
    id: str
    status: str
    queue_position: int | None
    error: str | None
    # The finished video's path on the OpenJutsu server, e.g. /api/jobs/<id>/outputs/<output>.
    video_url: str | None


@dataclass(frozen=True)
class OpenJutsuProgress:
    """The last progress event of a running job: the ComfyUI node and its sampler step."""

    node: str | None
    clip: int | None
    step: int | None
    steps: int | None


@dataclass(frozen=True)
class OpenJutsuModels:
    models: tuple[str, ...]
    loras: tuple[str, ...]
    # ComfyUI's models/text_encoders, where the visual describers live.
    text_encoders: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpenJutsuUpload:
    field: str
    path: str


class OpenJutsuClient(Protocol):
    def list_models(self, base_url: str) -> OpenJutsuModels:
        """ComfyUI's model lists, through OpenJutsu. Raises OpenJutsuError when unreachable."""
        ...

    def submit_job(
        self,
        base_url: str,
        fields: Sequence[tuple[str, str]],
        files: Sequence[OpenJutsuUpload],
    ) -> OpenJutsuJob:
        """POST /api/jobs as multipart. Raises OpenJutsuError with OpenJutsu's message on refusal."""
        ...

    def get_job(self, base_url: str, job_id: str) -> OpenJutsuJob: ...

    def cancel_job(self, base_url: str, job_id: str) -> None: ...

    def latest_progress(self, base_url: str, job_id: str) -> OpenJutsuProgress | None:
        """The newest progress event seen for the job, or None before the first one."""
        ...

    def download(self, base_url: str, url: str, dest_path: str) -> None: ...

    def free_comfyui_memory(self, comfyui_url: str) -> None:
        """Ask ComfyUI to unload its models and free VRAM (POST /free). Never raises."""
        ...


def job_from_payload(payload: Mapping[str, object]) -> OpenJutsuJob:
    """OpenJutsu's public job JSON (``publicJob`` in its lib/comfy.ts)."""
    video = payload.get("video")
    video_url: object = (
        cast(dict[str, object], video).get("url") if isinstance(video, dict) else None
    )
    position = payload.get("queuePosition")
    error = payload.get("error")
    return OpenJutsuJob(
        id=str(payload.get("id", "")),
        status=str(payload.get("status", "")),
        queue_position=position if isinstance(position, int) else None,
        error=error if isinstance(error, str) and error else None,
        video_url=video_url if isinstance(video_url, str) else None,
    )
