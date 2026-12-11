"""httpx implementation of OpenJutsuClient."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from services.openjutsu.openjutsu_client import (
    TERMINAL_STATUSES,
    OpenJutsuError,
    OpenJutsuJob,
    OpenJutsuModels,
    OpenJutsuProgress,
    OpenJutsuUpload,
    job_from_payload,
)

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 5.0
# Uploads stream the source video (OpenJutsu caps a request at 512 MB).
_UPLOAD_TIMEOUT = httpx.Timeout(600.0, connect=_CONNECT_TIMEOUT)
_SHORT_TIMEOUT = httpx.Timeout(30.0, connect=_CONNECT_TIMEOUT)
_DOWNLOAD_TIMEOUT = httpx.Timeout(600.0, connect=_CONNECT_TIMEOUT)
# The progress stream sends an event per sampler step; a long silence (a slow node) is normal.
_EVENTS_TIMEOUT = httpx.Timeout(connect=_CONNECT_TIMEOUT, read=None, write=30.0, pool=30.0)


def _base(base_url: str) -> str:
    parts = urlsplit(base_url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise OpenJutsuError("The OpenJutsu address must be an http:// or https:// URL.")
    return f"{parts.scheme}://{parts.netloc}"


def _error_message(response: httpx.Response, fallback: str) -> str:
    try:
        payload = response.json()
    except ValueError:
        return fallback
    if isinstance(payload, dict):
        error = payload.get("error")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if isinstance(error, str) and error:
            return error
    return fallback


def _object(response: httpx.Response) -> dict[str, object]:
    payload: object = response.json()
    if not isinstance(payload, dict):
        raise OpenJutsuError("OpenJutsu sent an unexpected reply.")
    return {str(k): v for k, v in payload.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def _names(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))  # pyright: ignore[reportUnknownVariableType]


def _form_data(fields: Sequence[tuple[str, str]]) -> dict[str, str | list[str]]:
    """httpx takes multipart fields as a dict; a repeated name (one per LoRA) becomes a list."""
    grouped: dict[str, list[str]] = {}
    for name, value in fields:
        grouped.setdefault(name, []).append(value)
    return {name: values[0] if len(values) == 1 else values for name, values in grouped.items()}


class OpenJutsuClientImpl:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._progress: dict[str, OpenJutsuProgress] = {}
        self._listeners: dict[str, threading.Thread] = {}

    def list_models(self, base_url: str) -> OpenJutsuModels:
        try:
            response = httpx.get(f"{_base(base_url)}/api/models", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError as exc:
            raise OpenJutsuError(f"OpenJutsu is not reachable at {base_url}.") from exc
        if response.status_code != 200:
            raise OpenJutsuError(_error_message(response, "OpenJutsu cannot read ComfyUI's model lists. Is ComfyUI running?"))
        payload = _object(response)
        return OpenJutsuModels(
            models=_names(payload.get("models")),
            loras=_names(payload.get("loras")),
            text_encoders=_names(payload.get("textEncoders")),
        )

    def submit_job(
        self,
        base_url: str,
        fields: Sequence[tuple[str, str]],
        files: Sequence[OpenJutsuUpload],
    ) -> OpenJutsuJob:
        with ExitStack() as stack:
            uploads = [
                (upload.field, (Path(upload.path).name, stack.enter_context(open(upload.path, "rb"))))
                for upload in files
            ]
            try:
                response = httpx.post(
                    f"{_base(base_url)}/api/jobs",
                    data=_form_data(fields),
                    files=uploads,
                    timeout=_UPLOAD_TIMEOUT,
                )
            except httpx.HTTPError as exc:
                raise OpenJutsuError(f"OpenJutsu is not reachable at {base_url}.") from exc
        if response.status_code not in (200, 202):
            raise OpenJutsuError(_error_message(response, f"OpenJutsu refused the job (HTTP {response.status_code})."))
        return job_from_payload(_object(response))

    def get_job(self, base_url: str, job_id: str) -> OpenJutsuJob:
        try:
            response = httpx.get(f"{_base(base_url)}/api/jobs/{job_id}", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError as exc:
            raise OpenJutsuError(f"OpenJutsu is not reachable at {base_url}.") from exc
        if response.status_code != 200:
            raise OpenJutsuError(_error_message(response, f"OpenJutsu could not check the job (HTTP {response.status_code})."))
        return job_from_payload(_object(response))

    def cancel_job(self, base_url: str, job_id: str) -> None:
        try:
            httpx.delete(f"{_base(base_url)}/api/jobs/{job_id}", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError:
            logger.warning("OpenJutsu job %s: cancel request failed", job_id)

    def latest_progress(self, base_url: str, job_id: str) -> OpenJutsuProgress | None:
        with self._lock:
            listener = self._listeners.get(job_id)
            if listener is None or not listener.is_alive():
                listener = threading.Thread(
                    target=self._listen, args=(_base(base_url), job_id), name=f"openjutsu-{job_id}", daemon=True
                )
                self._listeners[job_id] = listener
                listener.start()
            return self._progress.get(job_id)

    def _listen(self, base: str, job_id: str) -> None:
        """Keep the newest progress event of the job until its stream ends."""
        try:
            with httpx.stream("GET", f"{base}/api/jobs/{job_id}/events?kind=simple", timeout=_EVENTS_TIMEOUT) as response:
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        event: object = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                    if kind == "progress":
                        self._record(job_id, event)  # pyright: ignore[reportUnknownArgumentType]
                    elif kind == "status" and str(event.get("status")) in TERMINAL_STATUSES:  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                        return
        except httpx.HTTPError:
            logger.info("OpenJutsu job %s: progress stream closed", job_id)

    def _record(self, job_id: str, event: dict[str, object]) -> None:
        node = event.get("node")
        title = node.get("title") if isinstance(node, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        clip = node.get("clip") if isinstance(node, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        step = event.get("step")
        steps = event.get("steps")
        progress = OpenJutsuProgress(
            node=title if isinstance(title, str) else None,
            clip=clip if isinstance(clip, int) else None,
            step=step if isinstance(step, int) else None,
            steps=steps if isinstance(steps, int) else None,
        )
        with self._lock:
            self._progress[job_id] = progress

    def free_comfyui_memory(self, comfyui_url: str) -> None:
        try:
            httpx.post(
                f"{_base(comfyui_url)}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=_SHORT_TIMEOUT,
            )
        except (httpx.HTTPError, OpenJutsuError):
            logger.warning("Could not ask ComfyUI at %s to free its memory", comfyui_url)

    def download(self, base_url: str, url: str, dest_path: str) -> None:
        if not url.startswith("/api/jobs/"):
            raise OpenJutsuError("OpenJutsu sent an unexpected output address.")
        try:
            with httpx.stream("GET", f"{_base(base_url)}{url}", timeout=_DOWNLOAD_TIMEOUT) as response:
                if response.status_code != 200:
                    raise OpenJutsuError(f"OpenJutsu could not send the finished video (HTTP {response.status_code}).")
                with open(dest_path, "wb") as out:
                    for chunk in response.iter_bytes():
                        out.write(chunk)
        except httpx.HTTPError as exc:
            raise OpenJutsuError("The finished video could not be downloaded from OpenJutsu.") from exc
