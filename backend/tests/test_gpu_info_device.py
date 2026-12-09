"""GPU info must describe the card torch runs on, not NVML's first card."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

import services.gpu_info.gpu_info_impl as gpu_info_impl
from services.gpu_info.gpu_info_impl import GpuInfoImpl
from state.app_state_types import GpuSlot, VideoPipelineState
from tests.fakes.services import FakeFastVideoPipeline

_MIB = 1024 * 1024
_3080TI_UUID = "GPU-aaaa0000-0000-0000-0000-000000000000"
_3090_UUID = "GPU-bbbb1111-1111-1111-1111-111111111111"


def _stand_in_nvml(*, refuse_live_readings_for: str | None = None) -> ModuleType:
    """Two cards, numbered the way NVML numbers them: every card in the box.

    ``refuse_live_readings_for`` names a card whose driver won't report load or
    temperature, which some drivers and virtualised cards do.
    """
    cards = [
        (_3080TI_UUID, "RTX 3080 Ti", 12288, 2738, 3, 52),
        (_3090_UUID, "RTX 3090", 24576, 3043, 97, 71),
    ]

    def live(card: tuple[str, str, int, int, int, int], value: int) -> int:
        if card[0] == refuse_live_readings_for:
            raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
        return value

    nvml = ModuleType("pynvml")
    nvml.NVML_TEMPERATURE_GPU = 0  # type: ignore[attr-defined]
    nvml.nvmlInit = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetCount = lambda: len(cards)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByIndex = lambda index: cards[index]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByUUID = lambda uuid: next(c for c in cards if c[0] == uuid)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetUUID = lambda card: card[0]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetName = lambda card: card[1]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetMemoryInfo = lambda card: SimpleNamespace(  # type: ignore[attr-defined]
        total=card[2] * _MIB, used=card[3] * _MIB
    )
    nvml.nvmlDeviceGetUtilizationRates = lambda card: SimpleNamespace(  # type: ignore[attr-defined]
        gpu=live(card, card[4]), memory=0
    )
    nvml.nvmlDeviceGetTemperature = lambda card, _sensor: live(card, card[5])  # type: ignore[attr-defined]
    return nvml


@pytest.fixture
def torch_on_the_3090(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """CUDA_VISIBLE_DEVICES points torch at the 3090, which NVML numbers 1. One-GPU mode."""
    monkeypatch.setenv("OSM_HELPER_GPU", "off")
    monkeypatch.setattr(gpu_info_impl.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        gpu_info_impl.torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(uuid=_3090_UUID.removeprefix("GPU-"), total_memory=24576 * _MIB),
    )
    return monkeypatch


def test_gpu_info_reports_the_card_torch_uses_not_nvml_card_zero(torch_on_the_3090) -> None:
    # The old code asked NVML for card 0 and reported the 3080 Ti.
    torch_on_the_3090.setitem(sys.modules, "pynvml", _stand_in_nvml())

    info = GpuInfoImpl().get_gpu_info()

    assert info == {"name": "RTX 3090", "vram": 24576, "vramUsed": 3043}


def test_gpu_list_marks_only_the_card_torch_uses(torch_on_the_3090) -> None:
    # The monitor must flag the app's card by identity, not by position:
    # marking card 0 would point the user at the idle 3080 Ti.
    torch_on_the_3090.setitem(sys.modules, "pynvml", _stand_in_nvml())

    devices = GpuInfoImpl().get_gpu_devices()

    assert [(d["index"], d["name"], d["used_by_app"]) for d in devices] == [
        (0, "RTX 3080 Ti", False),
        (1, "RTX 3090", True),
    ]
    assert devices[1]["vram_mb"] == 24576
    assert devices[1]["vram_used_mb"] == 3043
    assert devices[1]["utilization_percent"] == 97
    assert devices[1]["temperature_c"] == 71


def test_gpu_list_keeps_a_card_whose_load_and_temperature_are_refused(torch_on_the_3090) -> None:
    # One card refusing a live reading must not blank the whole monitor.
    torch_on_the_3090.setitem(
        sys.modules, "pynvml", _stand_in_nvml(refuse_live_readings_for=_3080TI_UUID)
    )

    devices = GpuInfoImpl().get_gpu_devices()

    assert len(devices) == 2
    assert devices[0]["name"] == "RTX 3080 Ti"
    assert devices[0]["vram_used_mb"] == 2738
    assert devices[0]["utilization_percent"] is None
    assert devices[0]["temperature_c"] is None
    assert devices[1]["utilization_percent"] == 97


def test_gpu_devices_endpoint_names_the_loaded_model(client, test_state) -> None:
    # The monitor's "Loaded:" line comes from the app's GPU slot.
    test_state.gpu_info.gpu_devices = [
        {
            "index": 1,
            "name": "RTX 3090",
            "uuid": _3090_UUID,
            "vram_mb": 24576,
            "vram_used_mb": 20000,
            "utilization_percent": 97,
            "temperature_c": 71,
            "used_by_app": True,
            "app_role": "video",
        }
    ]

    empty = client.get("/api/gpu-devices").json()
    assert empty["loaded_model"] is None
    assert empty["devices"][0]["used_by_app"] is True

    test_state.state.gpu_slot = GpuSlot(
        active_pipeline=VideoPipelineState(
            pipeline=FakeFastVideoPipeline(),
            is_compiled=False,
            ltx_model_id="ltx-2.5-22b-distilled",
            loading_mode="full_models_loading",
        ),
    )
    loaded = client.get("/api/gpu-devices").json()
    assert loaded["loaded_model"] == "Video (ltx-2.5-22b-distilled)"
