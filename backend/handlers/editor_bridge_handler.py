"""OSM: the editor bridge. Lets the MCP server (or any local client) read and edit video editor projects.

Editor projects live in the app window, not in the backend, and the open editor holds its project in
memory. So an editor command is not run here: it is handed to the app window, which runs it with the
editor's own functions (the open editor updates live and each command is one Undo step) and sends the
result back.

The window long-polls ``next_command``: the request waits until a command arrives or ``wait`` runs out,
then the window polls again. ``call`` queues a command and waits for its result. The window counts as
connected while it is polling, or polled in the last few seconds (the gap between two polls).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import deque
from dataclasses import dataclass, field

from pydantic import JsonValue

from _routes._errors import HTTPError
from api_types import EditorBridgeCommand, EditorOp

logger = logging.getLogger(__name__)

# A window that polled this recently is between two polls, not gone.
CONNECTED_GRACE_SECONDS = 10.0
# Copying a big file into the project and making its thumbnails takes a while.
_OP_TIMEOUT_SECONDS: dict[EditorOp, float] = {"add_media": 50.0, "add_ingredient": 50.0, "add_ingredient_images": 50.0}
DEFAULT_OP_TIMEOUT_SECONDS = 15.0


@dataclass
class _Pending:
    command: EditorBridgeCommand
    result: asyncio.Future[tuple[bool, dict[str, JsonValue], str | None]] = field(repr=False)


class EditorBridgeHandler:
    def __init__(self) -> None:
        self._queue: deque[_Pending] = deque()
        self._by_id: dict[str, _Pending] = {}
        self._wakeup: asyncio.Event | None = None
        self._pollers = 0
        self._last_poll: float | None = None
        self._ids = itertools.count(1)

    def _event(self) -> asyncio.Event:
        if self._wakeup is None:
            self._wakeup = asyncio.Event()
        return self._wakeup

    @property
    def connected(self) -> bool:
        if self._pollers > 0:
            return True
        return self._last_poll is not None and time.monotonic() - self._last_poll < CONNECTED_GRACE_SECONDS

    async def call(
        self, op: EditorOp, args: dict[str, JsonValue], *, timeout: float | None = None
    ) -> dict[str, JsonValue]:
        """Run ``op`` in the app window and return its result. Raises ``HTTPError`` on failure."""
        if not self.connected:
            raise HTTPError(
                503,
                "The OSM Desktop window is not open, so the video editor cannot be reached. Open the app and try again.",
                code="EDITOR_NOT_CONNECTED",
            )
        loop = asyncio.get_running_loop()
        pending = _Pending(
            command=EditorBridgeCommand(id=f"cmd-{next(self._ids)}", op=op, args=args),
            result=loop.create_future(),
        )
        self._queue.append(pending)
        self._by_id[pending.command.id] = pending
        self._event().set()
        limit = timeout if timeout is not None else _OP_TIMEOUT_SECONDS.get(op, DEFAULT_OP_TIMEOUT_SECONDS)
        try:
            ok, result, error = await asyncio.wait_for(asyncio.shield(pending.result), limit)
        except TimeoutError as exc:
            raise HTTPError(
                504,
                f"The app window did not finish '{op}' within {limit:.0f} seconds.",
                code="EDITOR_TIMEOUT",
            ) from exc
        finally:
            self._by_id.pop(pending.command.id, None)
            if pending in self._queue:
                self._queue.remove(pending)
        if not ok:
            raise HTTPError(400, error or f"'{op}' failed in the editor.", code="EDITOR_COMMAND_FAILED")
        return result

    async def next_command(self, wait: float) -> EditorBridgeCommand | None:
        """The window's long poll: the next queued command, or None after ``wait`` seconds."""
        self._pollers += 1
        self._last_poll = time.monotonic()
        deadline = self._last_poll + wait
        try:
            while True:
                while self._queue:
                    pending = self._queue.popleft()
                    if not pending.result.done():
                        return pending.command
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                event = self._event()
                event.clear()
                try:
                    await asyncio.wait_for(event.wait(), remaining)
                except TimeoutError:
                    return None
        finally:
            self._pollers -= 1
            self._last_poll = time.monotonic()

    def complete(self, command_id: str, *, ok: bool, result: dict[str, JsonValue], error: str | None) -> bool:
        """Deliver the window's result. False when nobody waits for it any more (it timed out)."""
        pending = self._by_id.get(command_id)
        if pending is None or pending.result.done():
            logger.info("Editor bridge result for %s arrived after its caller stopped waiting", command_id)
            return False
        pending.result.set_result((ok, result, error))
        return True
