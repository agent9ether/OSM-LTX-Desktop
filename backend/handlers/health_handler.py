"""Health and hardware info handlers."""

from __future__ import annotations

from threading import RLock
from typing import TYPE_CHECKING

from api_types import (
    GpuDevice,
    GpuDevicesResponse,
    GpuInfoResponse,
    GpuTelemetry,
    HealthResponse,
    ModelStatusItem,
    MpsMemoryResponse,
)
from handlers.base import StateHandlerBase
from handlers.models_handler import ModelsHandler
from services.interfaces import GpuInfo
from state.app_state_types import (
    A2VPipelineState,
    AppState,
    GpuSlot,
    ICLoraState,
    RetakePipelineState,
    VideoPipelineState,
)

if TYPE_CHECKING:
    from runtime_config.runtime_config import RuntimeConfig

_BYTES_PER_MIB = 1024 * 1024


class HealthHandler(StateHandlerBase):
    def __init__(
        self,
        state: AppState,
        lock: RLock,
        models_handler: ModelsHandler,
        gpu_info: GpuInfo,
        config: RuntimeConfig,
    ) -> None:
        super().__init__(state, lock, config, gpu_info=gpu_info)
        self._models = models_handler

    def get_health(self) -> HealthResponse:
        active_model: str | None = None
        models_loaded = False

        with self._lock:
            match self.state.gpu_slot:
                case GpuSlot(active_pipeline=VideoPipelineState(pipeline=pipeline)):
                    active_model = pipeline.pipeline_kind
                    models_loaded = True
                case _:
                    pass

        downloaded_checkpoints = self._models.get_downloaded_checkpoints()

        return HealthResponse(
            status="ok",
            models_loaded=models_loaded,
            active_model=active_model,
            gpu_info=GpuTelemetry(**self._gpu.get_gpu_info()),
            sage_attention=self.config.use_sage_attention,
            models_status=[
                ModelStatusItem(
                    id="fast",
                    name="LTX-2 Fast",
                    loaded=models_loaded,
                    downloaded=any(cp_id.startswith("ltx-") for cp_id in downloaded_checkpoints),
                ),
            ],
        )

    def get_gpu_info(self) -> GpuInfoResponse:
        return GpuInfoResponse(
            cuda_available=self._gpu.get_cuda_available(),
            mps_available=self._gpu.get_mps_available(),
            gpu_available=self._gpu.get_gpu_available(),
            gpu_name=self._gpu.get_device_name(),
            vram_gb=self._gpu.get_vram_total_gb(),
            gpu_info=GpuTelemetry(**self._gpu.get_gpu_info()),
            total_vram_bytes=self._gpu.get_cuda_total_vram_bytes(),
            free_vram_bytes=self._gpu.get_free_cuda_vram_bytes(),
            total_ram_bytes=self._gpu.get_total_ram_bytes(),
            system=self.config.system or None,
            checkpoint_drive_type=self.config.checkpoint_drive_type,
            mps_pool_bytes=self._gpu.get_mps_pool_bytes(),
        )

    def get_gpu_devices(self) -> GpuDevicesResponse:
        return GpuDevicesResponse(
            devices=[GpuDevice(**device) for device in self._gpu.get_gpu_devices()],
            loaded_model=self._loaded_model_label(),
            helper_loaded=self._helper_label(),
            helper_available=self._gpu.get_helper_gpu_available(),
            helper_enabled=self.state.app_settings.use_helper_gpu,
        )

    def _helper_label(self) -> str | None:
        with self._lock:
            slot = self.state.gpu_slot
            content = None if slot is None else slot.active_pipeline
            if isinstance(content, VideoPipelineState):
                return content.pipeline.helper_gpu_summary()
            return None

    def _loaded_model_label(self) -> str | None:
        """Plain name for whatever occupies the app's GPU slot."""
        with self._lock:
            slot = self.state.gpu_slot
            if slot is None:
                return None
            content = slot.active_pipeline
            if isinstance(content, VideoPipelineState):
                return f"Video ({content.ltx_model_id})"
            if isinstance(content, ICLoraState):
                return f"IC-LoRA ({content.ltx_model_id})"
            if isinstance(content, A2VPipelineState):
                return f"Audio to video ({content.ltx_model_id})"
            if isinstance(content, RetakePipelineState):
                return f"Retake ({content.ltx_model_id})"
            return "Image generation"

    def get_mps_memory(self) -> MpsMemoryResponse:
        """Read-only Apple Silicon MPS memory snapshot (torch-tracked / driver-allocated /
        recommended-max, MiB). ``available`` is False off MPS. No side effects; torch is
        imported lazily so the call is cheap and safe on non-MPS hosts."""
        import sys

        import torch

        if sys.platform != "darwin" or not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return MpsMemoryResponse(available=False)
        try:
            return MpsMemoryResponse(
                available=True,
                allocated_mib=round(torch.mps.current_allocated_memory() / _BYTES_PER_MIB),
                driver_mib=round(torch.mps.driver_allocated_memory() / _BYTES_PER_MIB),
                recommended_max_mib=round(torch.mps.recommended_max_memory() / _BYTES_PER_MIB),
            )
        except Exception:  # noqa: BLE001
            return MpsMemoryResponse(available=False)
