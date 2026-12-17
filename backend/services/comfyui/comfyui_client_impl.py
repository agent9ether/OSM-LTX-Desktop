"""httpx implementation of ComfyUIClient."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from services.comfyui.comfyui_client import ComfyOutputImage, ComfyRun, ComfyUIError

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 5.0
# ComfyUI answers slowly while it loads a big model, so a short call still waits a while.
_SHORT_TIMEOUT = httpx.Timeout(30.0, connect=_CONNECT_TIMEOUT)
_TRANSFER_TIMEOUT = httpx.Timeout(300.0, connect=_CONNECT_TIMEOUT)


def _base(base_url: str) -> str:
    parts = urlsplit(base_url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ComfyUIError("The ComfyUI address must be an http:// or https:// URL.")
    return f"{parts.scheme}://{parts.netloc}"


def _unreachable(base_url: str) -> ComfyUIError:
    return ComfyUIError(f"ComfyUI is not reachable at {base_url}. Start ComfyUI, then try again.")


def _as_dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def _as_list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []  # pyright: ignore[reportUnknownArgumentType]


_MAX_MESSAGE = 300


def _short(text: str) -> str:
    """ComfyUI's "Value not in list" lists every file in the folder; keep the readable start."""
    return text if len(text) <= _MAX_MESSAGE else text[: _MAX_MESSAGE - 1].rstrip() + "…"


def refusal_message(payload: object) -> str:
    """ComfyUI's reason for refusing a prompt: the first node error, else its top-level error."""
    body = _as_dict(payload)
    for node_id, raw in _as_dict(body.get("node_errors")).items():
        node = _as_dict(raw)
        for err in _as_list(node.get("errors")):
            detail = _as_dict(err)
            message = str(detail.get("message") or "error")
            extra = str(detail.get("details") or "")
            return _short(f"ComfyUI node {node_id} ({node.get('class_type', '?')}): {message}{': ' + extra if extra else ''}")
    error = _as_dict(body.get("error"))
    message = error.get("message")
    if isinstance(message, str) and message:
        return f"ComfyUI refused the image job: {message}"
    return "ComfyUI refused the image job."


def run_from_history(entry: object) -> ComfyRun:
    """One /history entry: finished with its images, or failed with ComfyUI's exception message."""
    record = _as_dict(entry)
    status = _as_dict(record.get("status"))
    if status.get("status_str") == "error":
        for message in _as_list(status.get("messages")):
            parts = _as_list(message)
            if len(parts) == 2 and parts[0] == "execution_error":
                detail = _as_dict(parts[1])
                text = str(detail.get("exception_message") or "").strip()
                node_type = detail.get("node_type")
                where = f" in {node_type}" if isinstance(node_type, str) else ""
                return ComfyRun(state="failed", error=_short(f"ComfyUI failed{where}: {text or 'unknown error'}"))
        return ComfyRun(state="failed", error="ComfyUI could not finish the job.")
    found: dict[str, list[ComfyOutputImage]] = {"images": [], "gifs": []}
    for output in _as_dict(record.get("outputs")).values():
        for key, files in found.items():
            for raw in _as_list(_as_dict(output).get(key)):
                item = _as_dict(raw)
                filename = item.get("filename")
                if isinstance(filename, str) and item.get("type") == "output":
                    files.append(
                        ComfyOutputImage(filename=filename, subfolder=str(item.get("subfolder") or ""), type="output")
                    )
    images, videos = found["images"], found["gifs"]
    if not images and not videos and status.get("completed") is not True:
        return ComfyRun(state="running")
    return ComfyRun(state="succeeded", images=tuple(images), videos=tuple(videos))


class ComfyUIClientImpl:
    def list_models(self, base_url: str, folder: str) -> tuple[str, ...]:
        try:
            response = httpx.get(f"{_base(base_url)}/models/{folder}", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError as exc:
            raise _unreachable(base_url) from exc
        if response.status_code == 404:
            return ()
        if response.status_code != 200:
            raise ComfyUIError(f"ComfyUI could not list its {folder} (HTTP {response.status_code}).")
        return tuple(name for name in _as_list(response.json()) if isinstance(name, str))

    def upload_image(self, base_url: str, path: str) -> str:
        source = Path(path)
        try:
            with source.open("rb") as handle:
                response = httpx.post(
                    f"{_base(base_url)}/upload/image",
                    files={"image": (source.name, handle, "image/png")},
                    data={"overwrite": "true", "subfolder": "osm"},
                    timeout=_TRANSFER_TIMEOUT,
                )
        except httpx.HTTPError as exc:
            raise _unreachable(base_url) from exc
        if response.status_code != 200:
            raise ComfyUIError(f"ComfyUI refused an uploaded file (HTTP {response.status_code}).")
        body = _as_dict(response.json())
        name = body.get("name")
        if not isinstance(name, str):
            raise ComfyUIError("ComfyUI sent an unexpected reply to an upload.")
        saved_in = body.get("subfolder")
        return f"{saved_in}/{name}" if isinstance(saved_in, str) and saved_in else name

    def submit(self, base_url: str, graph: Mapping[str, object], client_id: str) -> str:
        try:
            response = httpx.post(
                f"{_base(base_url)}/prompt",
                json={"prompt": dict(graph), "client_id": client_id},
                timeout=_SHORT_TIMEOUT,
            )
        except httpx.HTTPError as exc:
            raise _unreachable(base_url) from exc
        if response.status_code != 200:
            try:
                payload: object = response.json()
            except ValueError:
                payload = None
            raise ComfyUIError(refusal_message(payload))
        prompt_id = _as_dict(response.json()).get("prompt_id")
        if not isinstance(prompt_id, str):
            raise ComfyUIError("ComfyUI sent an unexpected reply to the job.")
        return prompt_id

    def get_run(self, base_url: str, prompt_id: str) -> ComfyRun:
        base = _base(base_url)
        try:
            history = httpx.get(f"{base}/history/{prompt_id}", timeout=_SHORT_TIMEOUT)
            if history.status_code == 200:
                entry = _as_dict(history.json()).get(prompt_id)
                if entry is not None:
                    return run_from_history(entry)
            queue = httpx.get(f"{base}/queue", timeout=_SHORT_TIMEOUT)
            body = _as_dict(queue.json()) if queue.status_code == 200 else {}
            for key, state in (("queue_running", "running"), ("queue_pending", "queued")):
                for item in _as_list(body.get(key)):
                    parts = _as_list(item)
                    if len(parts) > 1 and parts[1] == prompt_id:
                        return ComfyRun(state=state)  # pyright: ignore[reportArgumentType]
            # The prompt may have finished between the two reads: ComfyUI writes history, then
            # takes it off the queue.
            again = httpx.get(f"{base}/history/{prompt_id}", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError as exc:
            raise _unreachable(base_url) from exc
        if again.status_code == 200:
            entry = _as_dict(again.json()).get(prompt_id)
            if entry is not None:
                return run_from_history(entry)
        return ComfyRun(state="missing")

    def free_models(self, base_url: str) -> bool:
        try:
            response = httpx.post(f"{_base(base_url)}/osm/free_models", timeout=_SHORT_TIMEOUT)
        except httpx.HTTPError as exc:
            raise _unreachable(base_url) from exc
        if response.status_code in (404, 405):
            return False
        if response.status_code != 200:
            message = _as_dict(response.json() if response.headers.get("content-type", "").startswith("application/json") else {}).get("error")
            raise ComfyUIError(str(message or f"ComfyUI could not free its memory (HTTP {response.status_code})."))
        logger.info("ComfyUI freed its models: %s", response.text[:200])
        return True

    def has_node(self, base_url: str, class_type: str) -> bool:
        try:
            response = httpx.get(f"{_base(base_url)}/object_info/{class_type}", timeout=_SHORT_TIMEOUT)
            return response.status_code == 200 and class_type in response.json()
        except (httpx.HTTPError, ComfyUIError, ValueError):
            return False

    def has_free_models(self, base_url: str) -> bool:
        try:
            response = httpx.get(f"{_base(base_url)}/osm/free_models", timeout=_SHORT_TIMEOUT)
        except (httpx.HTTPError, ComfyUIError):
            return False
        return response.status_code == 200

    def cancel(self, base_url: str, prompt_id: str) -> None:
        try:
            base = _base(base_url)
            httpx.post(f"{base}/queue", json={"delete": [prompt_id]}, timeout=_SHORT_TIMEOUT)
            httpx.post(f"{base}/interrupt", json={"prompt_id": prompt_id}, timeout=_SHORT_TIMEOUT)
        except (httpx.HTTPError, ComfyUIError):
            logger.warning("Could not cancel ComfyUI prompt %s", prompt_id)

    def download(self, base_url: str, image: ComfyOutputImage, dest_path: str) -> None:
        params = {"filename": image.filename, "subfolder": image.subfolder, "type": image.type}
        try:
            with httpx.stream("GET", f"{_base(base_url)}/view", params=params, timeout=_TRANSFER_TIMEOUT) as response:
                if response.status_code != 200:
                    raise ComfyUIError(f"ComfyUI could not send the finished file (HTTP {response.status_code}).")
                with open(dest_path, "wb") as out:
                    for chunk in response.iter_bytes():
                        out.write(chunk)
        except httpx.HTTPError as exc:
            raise ComfyUIError("The finished file could not be downloaded from ComfyUI.") from exc
