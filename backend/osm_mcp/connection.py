"""The file that tells the MCP bridge where the running backend is and how to sign in.

The backend writes it when it starts serving and removes it when it stops. The port is
fixed but the auth token changes on every launch, so a client cannot be configured with
them ahead of time. Only the user's own processes can read the data folder.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

CONNECTION_FILE_NAME = "mcp-connection.json"
APP_FOLDER_NAME = "OSMDesktop"
# Same override Electron reads (electron/app-paths.ts), then the one it passes the backend.
DATA_DIR_ENV_VARS = ("OSM_DESKTOP_DATA_DIR", "LTX_APP_DATA_DIR")


@dataclass(frozen=True)
class BackendConnection:
    url: str
    token: str
    pid: int


def default_data_dir() -> Path:
    """The app data folder, resolved the way Electron resolves it."""
    for name in DATA_DIR_ENV_VARS:
        override = os.environ.get(name, "").strip()
        if override and Path(override).is_absolute():
            return Path(override)
    home = Path.home()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(local) / APP_FOLDER_NAME
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / APP_FOLDER_NAME
    xdg = os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")
    return Path(xdg) / APP_FOLDER_NAME


def connection_file(data_dir: Path) -> Path:
    return data_dir / CONNECTION_FILE_NAME


def write_connection_file(data_dir: Path, connection: BackendConnection) -> Path:
    """Write atomically, readable by the owner only where the OS has POSIX modes."""
    path = connection_file(data_dir)
    tmp = path.with_name(f"{path.name}.{connection.pid}.tmp")
    payload = json.dumps({"url": connection.url, "token": connection.token, "pid": connection.pid})
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
    os.replace(tmp, path)
    return path


def remove_connection_file(data_dir: Path, pid: int) -> None:
    """Remove the file only if this process wrote it: a newer backend may have replaced it."""
    current = read_connection_file(data_dir)
    if current is not None and current.pid == pid:
        connection_file(data_dir).unlink(missing_ok=True)


def read_connection_file(data_dir: Path) -> BackendConnection | None:
    """None when the file is missing or unreadable."""
    try:
        raw: object = json.loads(connection_file(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    url = raw.get("url")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    token = raw.get("token")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    pid = raw.get("pid")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(url, str) or not isinstance(token, str) or not isinstance(pid, int):
        return None
    return BackendConnection(url=url, token=token, pid=pid)
