"""ComfyUI service protocol: image jobs on the user's own ComfyUI.

OSM: the Images page runs image models OSM does not load itself (FLUX.2 Klein, SD 1.5,
SDXL, Qwen Image Edit) on the user's ComfyUI. OSM builds the workflow, queues it,
follows it and downloads the finished image.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

ComfyRunState = Literal["queued", "running", "succeeded", "failed", "missing"]


class ComfyUIError(Exception):
    """ComfyUI refused a request or could not be reached. The message is fit to show."""


@dataclass(frozen=True)
class ComfyOutputImage:
    filename: str
    subfolder: str
    type: str


@dataclass(frozen=True)
class ComfyRun:
    state: ComfyRunState
    error: str | None = None
    images: tuple[ComfyOutputImage, ...] = ()


class ComfyUIClient(Protocol):
    def list_models(self, base_url: str, folder: str) -> tuple[str, ...]:
        """GET /models/<folder>. An unknown folder lists nothing. Raises ComfyUIError when unreachable."""
        ...

    def upload_image(self, base_url: str, path: str) -> str:
        """Upload a file to ComfyUI's input folder. Returns the name a LoadImage node takes."""
        ...

    def submit(self, base_url: str, graph: Mapping[str, object], client_id: str) -> str:
        """POST /prompt. Returns the prompt id. Raises ComfyUIError with ComfyUI's reason on refusal."""
        ...

    def get_run(self, base_url: str, prompt_id: str) -> ComfyRun: ...

    def cancel(self, base_url: str, prompt_id: str) -> None:
        """Drop the prompt from the queue, or interrupt it when it is running. Never raises."""
        ...

    def download(self, base_url: str, image: ComfyOutputImage, dest_path: str) -> None: ...
