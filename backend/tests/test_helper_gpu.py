"""Two-GPU split: text encoder and decoders on a helper card, transformer kept on the main card."""

from __future__ import annotations

import sys
from contextlib import AbstractContextManager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.loader.simple_builder import LoRARequest, SimpleBuilder
from ltx_pipelines.utils.gpu_model import gpu_model

import services.gpu_info.gpu_info_impl as gpu_info_impl
from inference import helper_gpu
from inference.helper_gpu import CardMemory, choose_helper_index
from inference.patches import diffusion_stage_cache as dsc
from inference.patches import diffvae_decode_vram as decode_patch
from services.gpu_info.gpu_info_impl import GpuInfoImpl
from state.app_state_types import GpuSlot, VideoPipelineState
from tests.fakes.services import FakeFastVideoPipeline

_GIB = 1024**3
_MIB = 1024**2
_MAIN = torch.device("cuda", 0)
_HELPER = torch.device("cuda", 1)


class _FakeModel:
    def __init__(self) -> None:
        self.freed_to: str | None = None

    def to(self, device: str) -> "_FakeModel":
        self.freed_to = device
        return self

    def dispose(self) -> None:
        self.freed_to = "meta"


class _FakeStage:
    """The private DiffusionStage surface diffusion_stage_cache reads (see its own tests)."""

    def __init__(self, checkpoint: str = "ckpt.safetensors", loras: tuple[LoRARequest, ...] = ()) -> None:
        self._builder = SimpleBuilder(object, (Path(checkpoint),), loras=loras)  # type: ignore[arg-type]
        self._is_streaming = False
        self._quantization = None
        self._compilation_config = None
        self._dtype = "bf16"
        self._device = _MAIN
        self._model_wrapper = None
        self._alloc_trim_strategy = AllocatorTrimStrategy.TRIM
        self.build_count = 0

    def _prepared_builder(self) -> object:
        return self._builder

    def _build_transformer(self, **_kwargs: object) -> _FakeModel:
        self.build_count += 1
        return _FakeModel()

    def _transformer_lifetime(self, transformer: _FakeModel) -> AbstractContextManager[_FakeModel]:
        return gpu_model(transformer, alloc_trim_strategy=self._alloc_trim_strategy)


def _run_stage(stage: _FakeStage) -> _FakeModel:
    with dsc._cached_transformer_ctx(stage) as model:  # type: ignore[arg-type]
        return model  # type: ignore[return-value]


@pytest.fixture(autouse=True)
def _reset_cache_state():
    dsc.set_enabled(True)
    dsc.evict()
    yield
    dsc.set_enabled(True)
    dsc.evict()


def test_helper_is_a_big_card_never_the_12gb_one() -> None:
    # The packed encoder alone is 11.5 GiB, so the 12 GB 3080 Ti can never be the helper.
    three_cards = [CardMemory(0, 24 * _GIB), CardMemory(1, 12 * _GIB), CardMemory(2, 24 * _GIB)]
    assert choose_helper_index(0, three_cards, override=None) == 2

    only_small = [CardMemory(0, 24 * _GIB), CardMemory(1, 12 * _GIB)]
    assert choose_helper_index(0, only_small, override=None) is None

    assert choose_helper_index(0, three_cards, override="off") is None
    assert choose_helper_index(0, [CardMemory(0, 24 * _GIB)], override=None) is None


def test_only_split_pipelines_keep_the_transformer_between_generations() -> None:
    kept = _FakeStage("split.safetensors")
    dsc.keep_between_generations(kept)  # type: ignore[arg-type]
    kept_model = _run_stage(kept)

    dsc.evict_between_generations()

    assert kept_model.freed_to is None
    assert _run_stage(kept) is kept_model
    assert kept.build_count == 1

    # A one-card pipeline's build still goes at the next generation start: its text encoder
    # is about to load on the same card.
    plain = _FakeStage("plain.safetensors")
    plain_model = _run_stage(plain)
    dsc.evict_between_generations()
    assert plain_model.freed_to == "meta"


def test_repeated_off_toggle_keeps_the_split_transformer() -> None:
    # start_generation re-pushes the Settings toggle ("off" by default) before every
    # generation. Evicting on every push threw the split's transformer away each time.
    dsc.set_enabled(False)
    kept = _FakeStage("split.safetensors")
    dsc.keep_between_generations(kept)  # type: ignore[arg-type]
    kept_model = _run_stage(kept)

    dsc.set_enabled(False)
    dsc.evict_between_generations()

    assert _run_stage(kept) is kept_model
    assert kept.build_count == 1

    # A real on-to-off change still frees a one-card pipeline's build.
    dsc.set_enabled(True)
    plain = _FakeStage("plain.safetensors")
    plain_model = _run_stage(plain)
    dsc.set_enabled(False)
    assert plain_model.freed_to == "meta"


class _FakeDecoder:
    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._checkpoint_path = "ltx-2.5-video-vae-conv-bf16.safetensors"

    @property
    def checkpoint_path(self) -> str:
        return self._checkpoint_path


def test_decoding_on_the_helper_card_keeps_the_transformer(monkeypatch) -> None:
    monkeypatch.setattr(decode_patch, "_orig_video_decoder_call", lambda *_args, **_kwargs: "ok")
    kept = _FakeStage("split.safetensors")
    dsc.keep_between_generations(kept)  # type: ignore[arg-type]
    kept_model = _run_stage(kept)

    assert decode_patch._patched_video_decoder_call(_FakeDecoder(_HELPER)) == "ok"  # type: ignore[arg-type]
    assert kept_model.freed_to is None

    # Decoding on the transformer's own card still frees it first, as before the split.
    assert decode_patch._patched_video_decoder_call(_FakeDecoder(_MAIN)) == "ok"  # type: ignore[arg-type]
    assert kept_model.freed_to == "meta"


def test_switching_pipelines_frees_the_kept_transformer(test_state, create_fake_model_files) -> None:
    # The kept build outlives its generation, so the next pipeline (another job type, other
    # LoRAs) would otherwise load on top of it.
    create_fake_model_files()
    test_state.pipelines.load_gpu_pipeline("fast")
    kept = _FakeStage("split.safetensors")
    dsc.keep_between_generations(kept)  # type: ignore[arg-type]
    kept_model = _run_stage(kept)

    test_state.pipelines.load_gpu_pipeline("fast", loras=[("other-lora.safetensors", 1.0)])
    assert kept_model.freed_to == "meta"

    second = _run_stage(kept)
    test_state.pipelines.unload_gpu_pipeline()
    assert second.freed_to == "meta"


def _three_card_nvml() -> ModuleType:
    cards = [
        ("GPU-aaaa0000-0000-0000-0000-000000000000", "RTX 3080 Ti", 12288),
        ("GPU-bbbb1111-1111-1111-1111-111111111111", "RTX 3090", 24576),
        ("GPU-cccc2222-2222-2222-2222-222222222222", "RTX 3090", 24576),
    ]
    nvml = ModuleType("pynvml")
    nvml.NVML_TEMPERATURE_GPU = 0  # type: ignore[attr-defined]
    nvml.nvmlInit = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetCount = lambda: len(cards)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByIndex = lambda index: cards[index]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByUUID = lambda uuid: next(c for c in cards if c[0] == uuid)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetUUID = lambda card: card[0]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetName = lambda card: card[1]  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetMemoryInfo = lambda card: SimpleNamespace(total=card[2] * _MIB, used=0)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetUtilizationRates = lambda _card: SimpleNamespace(gpu=0, memory=0)  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetTemperature = lambda _card, _sensor: 40  # type: ignore[attr-defined]
    return nvml


def test_gpu_list_shows_the_video_card_and_the_helper_card(monkeypatch, client, test_state) -> None:
    # CUDA_VISIBLE_DEVICES lists both 3090s: torch's cuda:0 and cuda:1 are NVML cards 1 and 2.
    monkeypatch.delenv(helper_gpu.HELPER_GPU_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "pynvml", _three_card_nvml())
    visible = {
        0: SimpleNamespace(uuid="bbbb1111-1111-1111-1111-111111111111", total_memory=24576 * _MIB),
        1: SimpleNamespace(uuid="cccc2222-2222-2222-2222-222222222222", total_memory=24576 * _MIB),
    }
    monkeypatch.setattr(gpu_info_impl.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_info_impl.torch.cuda, "device_count", lambda: len(visible))
    monkeypatch.setattr(gpu_info_impl.torch.cuda, "get_device_properties", lambda index: visible[index])

    devices = GpuInfoImpl().get_gpu_devices()

    assert [(d["name"], d["app_role"], d["used_by_app"]) for d in devices] == [
        ("RTX 3080 Ti", None, False),
        ("RTX 3090", "video", True),
        ("RTX 3090", "helper", True),
    ]

    # The helper card's "Loaded:" line comes from what the pipeline keeps there.
    pipeline = FakeFastVideoPipeline()
    pipeline.helper_summary = "Text encoder (kept loaded) + video/audio decoders"
    test_state.state.gpu_slot = GpuSlot(
        active_pipeline=VideoPipelineState(
            pipeline=pipeline,
            is_compiled=False,
            ltx_model_id="ltx-2.5-22b-distilled",
            loading_mode="full_models_loading",
        ),
    )
    data = client.get("/api/gpu-devices").json()
    assert data["helper_loaded"] == "Text encoder (kept loaded) + video/audio decoders"
    assert data["loaded_model"] == "Video (ltx-2.5-22b-distilled)"
