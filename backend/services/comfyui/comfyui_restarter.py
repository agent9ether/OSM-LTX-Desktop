"""Restarting the user's ComfyUI, the one release of its memory that does not spike RAM.

OSM: when ComfyUI lets go of a model (unload, or even a dropped cache) it first copies the weights
from the GPU into RAM. With a video model and its text encoder loaded that is 20-28 GB, more than a
48 GB PC has free next to OSM. Ending the ComfyUI process frees everything at once, so after a video
job OSM restarts ComfyUI with the user's own service script.
"""

from __future__ import annotations

from typing import Protocol


class ComfyUIRestarter(Protocol):
    def restart(self, script: str, base_url: str) -> None:
        """Stop and start ComfyUI with ``script`` (run as ``script -Action Stop`` then ``-Action Start``)
        and wait until it answers at ``base_url``. Raises ComfyUIError when that fails."""
        ...
