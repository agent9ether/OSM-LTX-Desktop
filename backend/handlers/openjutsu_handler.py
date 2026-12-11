"""OSM: whether the user's OpenJutsu app can take a Character Swap (services/openjutsu)."""

from __future__ import annotations

import threading
from collections.abc import Callable

from api_types import CharacterSwapFailureResponse, OpenJutsuStatusResponse
from services.features.video.character_swap import H3_MODEL
from services.openjutsu.openjutsu_client import OpenJutsuClient, OpenJutsuError


class OpenJutsuHandler:
    def __init__(self, client: OpenJutsuClient | None, base_url: Callable[[], str]) -> None:
        self._client = client
        self._base_url = base_url
        self._failures_lock = threading.Lock()
        # generation id -> why its swap failed. In memory: a restart forgets them.
        self._failures: dict[str, str] = {}

    def record_failure(self, generation_id: str, message: str) -> None:
        with self._failures_lock:
            self._failures[generation_id] = message

    def failure(self, generation_id: str) -> CharacterSwapFailureResponse:
        with self._failures_lock:
            return CharacterSwapFailureResponse(message=self._failures.get(generation_id))

    def status(self) -> OpenJutsuStatusResponse:
        url = self._base_url()
        if self._client is None:
            return OpenJutsuStatusResponse(url=url, reachable=False, error="Character Swap is not available in this build.")
        try:
            models = self._client.list_models(url)
        except OpenJutsuError as exc:
            return OpenJutsuStatusResponse(url=url, reachable=False, error=str(exc))
        if H3_MODEL not in models.models:
            return OpenJutsuStatusResponse(
                url=url,
                reachable=False,
                error=f"OpenJutsu's ComfyUI does not have the MiniMax H3 model ({H3_MODEL}).",
            )
        return OpenJutsuStatusResponse(url=url, reachable=True)
