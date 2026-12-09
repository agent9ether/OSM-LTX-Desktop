"""HTTP access to the running OSM Desktop backend, with errors an agent can act on."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import httpx

from osm_mcp.connection import BackendConnection, connection_file, read_connection_file

ClientFactory = Callable[[BackendConnection], httpx.Client]

_START_APP_HINT = "Start OSM Desktop, wait for it to finish loading, then try again."


class OsmError(Exception):
    """A failure to report to the agent as-is. The message says what to do next."""


class OsmNotRunning(OsmError):
    pass


class OsmAuthRejected(OsmError):
    pass


def default_client(connection: BackendConnection) -> httpx.Client:
    headers = {"Authorization": f"Bearer {connection.token}"} if connection.token else {}
    # Generation calls only queue work, so a short timeout is fine. Asset import probes the file.
    return httpx.Client(base_url=connection.url, headers=headers, timeout=60.0)


class OsmBackend:
    """One client for one backend launch. Raises OsmError for every failure."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client = client
        self._url = url

    def close(self) -> None:
        self._client.close()

    def get(self, path: str, params: dict[str, str | int] | None = None) -> object:
        return self._request("GET", path, params=params)

    def post(self, path: str, body: dict[str, object] | None = None) -> object:
        return self._request("POST", path, json=body)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
        json: dict[str, object] | None = None,
    ) -> object:
        try:
            response = self._client.request(method, path, params=params, json=json)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise OsmNotRunning(
                f"OSM Desktop isn't running: nothing answered at {self._url}. {_START_APP_HINT}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OsmError(f"Lost the connection to OSM Desktop at {self._url}: {exc}") from exc
        if response.status_code == 401:
            raise OsmAuthRejected(
                "OSM Desktop rejected the saved sign-in token. The connection file is from an "
                "older launch; restart OSM Desktop so it writes a fresh one."
            )
        if response.status_code >= 400:
            code, message = _error_fields(response)
            raise OsmError(f"OSM Desktop refused the request ({response.status_code} {code}): {message}")
        if not response.content:
            return None
        return cast(object, response.json())


def _error_fields(response: httpx.Response) -> tuple[str, str]:
    try:
        body: object = response.json()
    except ValueError:
        return "ERROR", response.text[:300]
    if isinstance(body, dict):
        fields = cast(dict[str, object], body)
        return str(fields.get("code", "ERROR")), str(fields.get("message", ""))
    return "ERROR", str(body)[:300]


def connect(data_dir: Path, make_client: ClientFactory = default_client) -> OsmBackend:
    connection = read_connection_file(data_dir)
    if connection is None:
        raise OsmNotRunning(
            f"OSM Desktop isn't running: there is no {connection_file(data_dir).name} in "
            f"{data_dir}. {_START_APP_HINT} If the app is open, check that OSM_DESKTOP_DATA_DIR "
            "in the MCP server's config matches the app's data folder."
        )
    return OsmBackend(make_client(connection), connection.url)
