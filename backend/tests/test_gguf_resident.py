"""Tests for the gguf_resident_transformer patch: packed GGUF transformers stay on the GPU when they fit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.types import OffloadMode

from inference.patches import gguf_resident_transformer as grt

_HEADROOM = 6 * 1024**3


@dataclass
class _Props:
    total_memory: int


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Replace the wrapped upstream ``from_checkpoint`` with a recorder of its kwargs."""
    calls: list[dict[str, object]] = []

    def _record(_cls: object, _path: str, *_args: object, **kwargs: object) -> str:
        calls.append(dict(kwargs))
        return "stage"

    monkeypatch.setattr(grt, "_orig_from_checkpoint", _record)
    return calls


def _fake_gpu(monkeypatch: pytest.MonkeyPatch, total_memory: int, *, available: bool = True) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: _Props(total_memory))


def _checkpoint(tmp_path: Path, name: str = "model.osm.safetensors") -> Path:
    path = tmp_path / name
    path.write_bytes(b"x" * 1000)
    return path


def _load(path: Path, device: str = "cuda:0") -> None:
    grt._from_checkpoint(DiffusionStage, str(path), offload_mode=OffloadMode.CPU, device=torch.device(device))  # noqa: SLF001


def test_packed_checkpoint_that_fits_is_built_resident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, object]]
) -> None:
    _fake_gpu(monkeypatch, total_memory=1000 + _HEADROOM)

    _load(_checkpoint(tmp_path))

    assert recorded[0]["offload_mode"] == OffloadMode.NONE


def test_packed_checkpoint_without_headroom_keeps_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, object]]
) -> None:
    _fake_gpu(monkeypatch, total_memory=1000 + _HEADROOM - 1)

    _load(_checkpoint(tmp_path))

    assert recorded[0]["offload_mode"] == OffloadMode.CPU


def test_non_packed_checkpoint_keeps_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, object]]
) -> None:
    _fake_gpu(monkeypatch, total_memory=100 * 1024**3)

    _load(_checkpoint(tmp_path, "model.safetensors"))

    assert recorded[0]["offload_mode"] == OffloadMode.CPU


def test_without_cuda_keeps_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: list[dict[str, object]]
) -> None:
    _fake_gpu(monkeypatch, total_memory=100 * 1024**3, available=False)

    _load(_checkpoint(tmp_path))
    _load(_checkpoint(tmp_path), device="cpu")

    assert [call["offload_mode"] for call in recorded] == [OffloadMode.CPU, OffloadMode.CPU]
