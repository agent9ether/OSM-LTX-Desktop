"""OSM: Settings > Models > GGUF models. Import, list, choose and delete packed GGUF models.

An import converts a picked ``.gguf`` file (an LTX 2.5 transformer or the LTX 2.5 Gemma text encoder)
into ``<models dir>/ltx-2.5/<checkpoint id>-<quant>.osm.safetensors`` in the background. The packer
writes to a ``.part`` file and renames it only when the whole file is written, so a failed or
cancelled import never shows up in the list.

A fine-tuned Gemma GGUF that holds only weights borrows the Gemma config and tokenizer files from a
text encoder already installed (``inference.gguf.pack.read_gemma_donor``), after its tensors are
checked against that encoder.

The transformer in use is the ``ltx_transformer_path`` setting, else the bf16 checkpoint, else the
first packed transformer by name. The text encoder in use is the ``ltx_text_encoder_path`` setting,
else the bf16 checkpoint, else the first packed text encoder by name (the same order
``model_download_specs`` resolves).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock
from typing import TYPE_CHECKING

from _routes._errors import HTTPError
from api_types import GgufImportProgress, GgufModelItem, GgufModelsResponse, ModelCheckpointID
from handlers.base import resolve_models_dir
from inference.gguf.format import GGUFFile, read_gguf
from runtime_config.gguf_models import (
    TEXT_ENCODER_CP_ID,
    GgufModelKind,
    family_dir,
    find_packed_model,
    list_packed_models,
    packed_file_name,
    quant_label,
)
from runtime_config.model_download_specs import get_existing_cp_path, resolve_model_path
from services.interfaces import TaskRunner
from state.app_settings import UpdateSettingsRequest
from state.app_state_types import AppState

if TYPE_CHECKING:
    from inference.gguf.pack import GemmaDonor
    from handlers.generation_handler import GenerationHandler
    from handlers.pipelines_handler import PipelinesHandler
    from handlers.settings_handler import SettingsHandler
    from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)

# Room left on the drive after the import, so a full disk does not break the rest of the app.
_FREE_SPACE_MARGIN_BYTES = 2 * 1024**3


class _Cancelled(Exception):
    pass


def _existing(models_dir: Path, cp_id: ModelCheckpointID) -> list[Path]:
    try:
        return [get_existing_cp_path(models_dir, cp_id)]
    except FileNotFoundError:
        return []


@dataclass(frozen=True, slots=True)
class _ImportPlan:
    source: Path
    kind: GgufModelKind
    target: Path
    total_bytes: int
    donor: GemmaDonor | None = None


def find_gemma_donor(models_dir: Path) -> GemmaDonor | None:
    """The installed LTX 2.5 Gemma encoder a weights-only GGUF can borrow from (bf16 file first)."""
    from inference.gguf.pack import read_gemma_donor

    candidates = _existing(models_dir, TEXT_ENCODER_CP_ID)
    candidates += [m.path for m in list_packed_models(models_dir) if m.kind == "text_encoder"]
    for path in dict.fromkeys(candidates):
        donor = read_gemma_donor(path)
        if donor is not None:
            return donor
    return None


def _read_plan(source: Path, folder: Path, models_dir: Path) -> tuple[_ImportPlan, GGUFFile]:
    """Check the GGUF holds an LTX 2.5 model and work out where it goes. Raises ``HTTPError``."""
    from inference.gguf.pack import needs_gemma_donor, packed_kind, packed_payload_bytes

    try:
        gguf = read_gguf(source)
    except (ValueError, OSError) as exc:
        raise HTTPError(
            400,
            "This GGUF is not an LTX 2.5 transformer or LTX 2.5 Gemma text encoder.",
            code="GGUF_NOT_SUPPORTED",
        ) from exc
    donor: GemmaDonor | None = None
    if needs_gemma_donor(gguf):
        donor = find_gemma_donor(models_dir)
        if donor is None:
            raise HTTPError(
                400,
                "This Gemma GGUF holds only weights, without the model configuration and tokenizer files. "
                "OSM copies those from the LTX 2.5 Gemma text encoder, so install that encoder first.",
                code="GGUF_NEEDS_TEXT_ENCODER",
            )
    try:
        kind = packed_kind(gguf, donor)
    except (ValueError, OSError) as exc:
        raise HTTPError(
            400,
            "This GGUF is not an LTX 2.5 transformer or LTX 2.5 Gemma text encoder.",
            code="GGUF_NOT_SUPPORTED",
        ) from exc
    metadata = gguf.metadata
    if kind == "transformer" and not str(metadata.get("model_version", "")).startswith("2.5"):
        raise HTTPError(
            400,
            f"This GGUF is an LTX {metadata.get('model_version', 'unknown')} transformer. "
            "OSM Desktop only uses LTX 2.5 GGUF models.",
            code="GGUF_NOT_SUPPORTED",
        )
    if kind == "text_encoder" and metadata.get("general.architecture") != "gemma4":
        raise HTTPError(
            400,
            "This GGUF is not the LTX 2.5 Gemma 4 text encoder.",
            code="GGUF_NOT_SUPPORTED",
        )
    try:
        total = packed_payload_bytes(gguf, donor)
    except ValueError as exc:
        raise HTTPError(400, str(exc), code="GGUF_NOT_SUPPORTED") from exc
    layer_qtypes = [t.qtype.name for t in gguf.tensors if not t.qtype.is_float and not t.qtype.is_raw]
    target = folder / packed_file_name(kind, quant_label(metadata, layer_qtypes))
    return _ImportPlan(source=source, kind=kind, target=target, total_bytes=total, donor=donor), gguf


class GgufModelsHandler:
    def __init__(
        self,
        *,
        state: AppState,
        lock: RLock,
        config: RuntimeConfig,
        task_runner: TaskRunner,
        settings: SettingsHandler,
        pipelines: PipelinesHandler,
        generation: GenerationHandler,
    ) -> None:
        self._state, self._lock, self._config, self._tasks = state, lock, config, task_runner
        self._settings = settings
        self._pipelines = pipelines
        self._generation = generation
        self._progress: GgufImportProgress | None = None
        self._cancel = Event()

    @property
    def _models_dir(self) -> Path:
        return resolve_models_dir(self._state, self._config)

    # ---- listing ---------------------------------------------------------------------------

    def _in_use_paths(self) -> set[Path]:
        """Resolved paths of the transformer and text encoder the next generation loads."""
        in_use: list[Path] = []
        override = self._state.app_settings.ltx_transformer_path.strip()
        if override:
            in_use.append(Path(override))
        else:
            in_use.extend(_existing(self._models_dir, "ltx-2.5-22b-distilled"))
        encoder = self._state.app_settings.ltx_text_encoder_path.strip()
        if encoder:
            in_use.append(Path(encoder))
        else:
            in_use.extend(_existing(self._models_dir, TEXT_ENCODER_CP_ID))
        return {path.resolve() for path in in_use}

    def list_models(self) -> GgufModelsResponse:
        models = list_packed_models(self._models_dir)
        in_use = self._in_use_paths()
        original = resolve_model_path(self._models_dir, "ltx-2.5-22b-distilled")
        with self._lock:
            progress = self._progress.model_copy() if self._progress else None
        return GgufModelsResponse(
            folder=str(family_dir(self._models_dir)),
            models=[
                GgufModelItem(
                    file_name=m.path.name,
                    path=str(m.path),
                    kind=m.kind,
                    quant=m.quant,
                    size_bytes=m.size_bytes,
                    in_use=m.path.resolve() in in_use,
                )
                for m in models
            ],
            original_transformer_available=original.is_file(),
            import_progress=progress,
        )

    # ---- import ----------------------------------------------------------------------------

    def start_import(self, gguf_path: str) -> GgufImportProgress:
        source = Path(gguf_path.strip())
        if source.suffix.lower() != ".gguf" or not source.is_file():
            raise HTTPError(400, "Pick a .gguf file.", code="GGUF_NOT_FOUND")
        with self._lock:
            if self._progress is not None and self._progress.status == "converting":
                raise HTTPError(409, "Another GGUF is being imported. Wait for it to finish.", code="GGUF_IMPORT_RUNNING")

        folder = family_dir(self._models_dir)
        plan, gguf = _read_plan(source, folder, self._models_dir)
        if plan.target.exists():
            raise HTTPError(
                409,
                f"{plan.target.name} is already imported. Delete it first to import it again.",
                code="GGUF_ALREADY_IMPORTED",
            )
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free
        if free < plan.total_bytes + _FREE_SPACE_MARGIN_BYTES:
            raise HTTPError(
                507,
                f"Not enough free space on the models drive: the import needs "
                f"{(plan.total_bytes + _FREE_SPACE_MARGIN_BYTES) / 1024**3:.1f} GB and "
                f"{free / 1024**3:.1f} GB is free.",
                code="GGUF_NO_SPACE",
            )

        with self._lock:
            if self._progress is not None and self._progress.status == "converting":
                raise HTTPError(409, "Another GGUF is being imported. Wait for it to finish.", code="GGUF_IMPORT_RUNNING")
            self._cancel.clear()
            self._progress = GgufImportProgress(
                status="converting",
                source_name=source.name,
                kind=plan.kind,
                file_name=plan.target.name,
                total_bytes=plan.total_bytes,
            )
            started = self._progress.model_copy()

        self._tasks.run_background(
            self._worker(plan, gguf),
            task_name="gguf-import",
            on_error=self._failed,
            daemon=True,
        )
        return started

    def _worker(self, plan: _ImportPlan, gguf: GGUFFile) -> Callable[[], None]:
        from inference.gguf.pack import pack_gguf

        def on_progress(written: int, total: int) -> None:
            if self._cancel.is_set():
                raise _Cancelled()
            with self._lock:
                if self._progress is not None:
                    self._progress.written_bytes = written
                    self._progress.total_bytes = total

        def run() -> None:
            try:
                pack_gguf(plan.source, plan.target, gguf=gguf, on_progress=on_progress, donor=plan.donor)
            except _Cancelled:
                with self._lock:
                    if self._progress is not None:
                        self._progress.status = "cancelled"
                return
            logger.info("Imported GGUF %s as %s", plan.source, plan.target)
            with self._lock:
                if self._progress is not None:
                    self._progress.status = "complete"
                    self._progress.written_bytes = self._progress.total_bytes

        return run

    def _failed(self, exc: Exception) -> None:
        message = str(exc) if isinstance(exc, ValueError) else "The import failed. Check the free disk space and try again."
        if isinstance(exc, OSError) and exc.strerror:
            message = f"The import failed: {exc.strerror}."
        with self._lock:
            if self._progress is not None:
                self._progress.status = "error"
                self._progress.error = message

    def cancel_import(self) -> None:
        with self._lock:
            if self._progress is not None and self._progress.status == "converting":
                self._cancel.set()

    def dismiss_import(self) -> None:
        """Clear a finished import's message. A running import keeps going."""
        with self._lock:
            if self._progress is not None and self._progress.status != "converting":
                self._progress = None

    # ---- choose / delete -------------------------------------------------------------------

    def use_transformer(self, file_name: str | None) -> None:
        self._use("transformer", "ltx_transformer_path", file_name)

    def use_text_encoder(self, file_name: str | None) -> None:
        self._use("text_encoder", "ltx_text_encoder_path", file_name)

    def _use(self, kind: GgufModelKind, setting: str, file_name: str | None) -> None:
        path = ""
        if file_name is not None:
            found = find_packed_model(self._models_dir, file_name)
            if found is None or found.kind != kind:
                label = "transformer" if kind == "transformer" else "text encoder"
                raise HTTPError(404, f"That GGUF {label} is not in the models folder.", code="GGUF_NOT_FOUND")
            path = str(found.path)
        current: str = getattr(self._state.app_settings, setting)
        if path == current.strip():
            return
        # A resident pipeline keeps its models, so switching unloads it. Not mid-generation.
        if not self._generation.try_reserve_generation_start():
            raise HTTPError(409, "Wait for the current generation to finish before switching models.", code="GGUF_IN_USE")
        try:
            self._settings.update_settings(UpdateSettingsRequest.model_validate({setting: path}))
            self._pipelines.unload_gpu_pipeline()
        finally:
            self._generation.release_generation_start_reservation()

    def delete_model(self, file_name: str) -> None:
        found = find_packed_model(self._models_dir, file_name)
        if found is None:
            raise HTTPError(404, "That GGUF model is not in the models folder.", code="GGUF_NOT_FOUND")
        if not self._generation.try_reserve_generation_start():
            raise HTTPError(409, "Wait for the current generation to finish before deleting a model.", code="GGUF_IN_USE")
        try:
            # The loaded pipeline may hold the file open, and Windows will not delete an open file.
            self._pipelines.unload_gpu_pipeline()
            try:
                found.path.unlink()
            except PermissionError as exc:
                raise HTTPError(
                    409,
                    "Windows still has this file open. Restart OSM Desktop, then delete it.",
                    code="GGUF_IN_USE",
                ) from exc
            for setting in ("ltx_transformer_path", "ltx_text_encoder_path"):
                chosen: str = getattr(self._state.app_settings, setting)
                if Path(chosen.strip() or ".") == found.path:
                    self._settings.update_settings(UpdateSettingsRequest.model_validate({setting: ""}))
            logger.info("Deleted GGUF model %s", found.path)
        finally:
            self._generation.release_generation_start_reservation()
