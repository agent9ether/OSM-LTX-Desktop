"""GPU info must describe the card torch runs on, not NVML's first card."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import services.gpu_info.gpu_info_impl as gpu_info_impl
from services.gpu_info.gpu_info_impl import GpuInfoImpl

_MIB = 1024 * 1024


def _stand_in_nvml() -> ModuleType:
    """Two cards, numbered the way NVML numbers them: every card in the box."""
    cards = [
        ("GPU-aaaa0000-0000-0000-0000-000000000000", "RTX 3080 Ti", 12288, 2738),
        ("GPU-bbbb1111-1111-1111-1111-111111111111", "RTX 3090", 24576, 3043),
    ]
    nvml = ModuleType("pynvml")
    nvml.nvmlInit = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByIndex = lambda index: cards[index]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByUUID = lambda uuid: next(c for c in cards if c[0] == uuid)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetName = lambda card: card[1]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetMemoryInfo = lambda card: SimpleNamespace(  # type: ignore[attr-defined]
        total=card[2] * _MIB, used=card[3] * _MIB
    )
    return nvml


def test_gpu_info_reports_the_card_torch_uses_not_nvml_card_zero(monkeypatch) -> None:
    # CUDA_VISIBLE_DEVICES points torch at the 3090, which NVML numbers 1.
    # The old code asked NVML for card 0 and reported the 3080 Ti.
    monkeypatch.setitem(sys.modules, "pynvml", _stand_in_nvml())
    monkeypatch.setattr(gpu_info_impl.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        gpu_info_impl.torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(uuid="bbbb1111-1111-1111-1111-111111111111", total_memory=24576 * _MIB),
    )

    info = GpuInfoImpl().get_gpu_info()

    assert info == {"name": "RTX 3090", "vram": 24576, "vramUsed": 3043}
