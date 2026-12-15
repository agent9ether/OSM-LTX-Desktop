"""PowerShell implementation of ComfyUIRestarter (the user's comfy-service.ps1 style script)."""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

import httpx

from services.comfyui.comfyui_client import ComfyUIError

logger = logging.getLogger(__name__)

_SCRIPT_TIMEOUT_SECONDS = 180
# ComfyUI imports its custom nodes before it answers: a minute or two.
_READY_TIMEOUT_SECONDS = 360.0
_READY_POLL_SECONDS = 3.0


class ComfyUIRestarterImpl:
    def restart(self, script: str, base_url: str) -> None:
        path = Path(script)
        if not path.is_file():
            raise ComfyUIError(f"The ComfyUI restart script {script} does not exist.")
        for action in ("Stop", "Start"):
            try:
                # No pipes: "Start" launches ComfyUI, which would inherit them and keep them open, so
                # reading the script's output would wait for as long as ComfyUI runs.
                result = subprocess.run(
                    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path), "-Action", action],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=_SCRIPT_TIMEOUT_SECONDS,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ComfyUIError(f"Could not {action.lower()} ComfyUI with {path.name}: {exc}") from exc
            if result.returncode != 0:
                raise ComfyUIError(f"{path.name} -Action {action} failed (exit code {result.returncode}).")
            logger.info("ComfyUI %s done (%s)", action.lower(), path.name)
        deadline = time.monotonic() + _READY_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url.rstrip('/')}/queue", timeout=5.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(_READY_POLL_SECONDS)
        raise ComfyUIError(f"ComfyUI did not come back at {base_url} within {_READY_TIMEOUT_SECONDS / 60:.0f} minutes.")
