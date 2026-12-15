"""Character Swap: the main person of a video becomes the character in a photo.

OSM: the swap runs on the user's local OpenJutsu app (services/openjutsu), which drives
ComfyUI and MiniMax H3. This executor frees OSM's GPU memory first (OpenJutsu's ComfyUI uses
the same cards), sends the job, reports its progress, and downloads the finished video into
the output slot. The job holds the local lane, so OSM's own generations wait meanwhile.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from api_types import CharacterSwapInputs, CharacterSwapParams
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.features.video.image_to_video import AssetResolver
from services.features.video.job_common import model_from_spec, require_existing_asset
from services.features.video.text_to_video import (
    VIDEO_OUTPUT_PLAN,
    require_supported_contract_version,
    require_video_output,
)
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.comfyui.comfyui_client import ComfyUIError
from services.openjutsu.openjutsu_client import (
    OpenJutsuClient,
    OpenJutsuError,
    OpenJutsuJob,
    OpenJutsuModels,
    OpenJutsuProgress,
    OpenJutsuUpload,
)
from services.records import GenerationRecord

logger = logging.getLogger(__name__)

FEATURE = "character-swap"
OPENJUTSU_UNAVAILABLE = "OPENJUTSU_UNAVAILABLE"
OPENJUTSU_FAILED = "OPENJUTSU_FAILED"

# OpenJutsu's defaults (DEFAULT_MODEL in its lib/model.ts and the Simple form).
H3_MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_SPEED_LORA = "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"
# Qwen3-VL 4B, the smaller describer OpenJutsu offers. OpenJutsu sends only its default 8B describer
# to a remote PC, so naming this one keeps the describer on this computer.
SMALL_DESCRIBER = "qwen3vl_4b_fp8_scaled.safetensors"
H3_STEPS = 6
MOTION_SIZE = 768
CLIP_SECONDS = 6
POLL_SECONDS = 2.0
# ComfyUI answers slowly while H3 renders (25 s+ seen), so OpenJutsu's job API times out now and
# then. A status check that fails is retried; only this long without any answer fails the swap.
UNANSWERED_LIMIT_SECONDS = 600.0


@dataclass(frozen=True)
class SwapRun:
    """The form OSM sends for one swap."""

    fields: tuple[tuple[str, str], ...]
    uploads: tuple[OpenJutsuUpload, ...]


def plan_swap_run(
    params: CharacterSwapParams,
    *,
    video_path: str,
    character_path: str,
    seed: int,
    models: OpenJutsuModels,
    describer: str = "default",
) -> SwapRun:
    """OpenJutsu's Simple mode form for the params, with ComfyUI's H3 model and speed LoRA."""
    if H3_MODEL not in models.models:
        raise CapabilityFailedError(
            f"OpenJutsu's ComfyUI does not have the MiniMax H3 model ({H3_MODEL}). Install it, then try again.",
            code=OPENJUTSU_UNAVAILABLE,
        )
    fields: list[tuple[str, str]] = [
        ("mode", "simple"),
        ("role", params.role.strip()),
        ("no_lip_sync", "false" if params.keepLipSync else "true"),
        ("hat_fix", "false"),
        ("margin", "normal"),
        ("target", "person"),
        ("resolution", params.resolution),
        ("seed", str(seed)),
        ("clip_seconds", str(CLIP_SECONDS)),
        ("motion", str(MOTION_SIZE)),
        ("steps", str(H3_STEPS)),
        ("model", H3_MODEL),
        ("acceleration", "none"),
    ]
    if params.lengthSeconds > 0:
        fields += [("start", f"{params.startSeconds:.2f}"), ("length", f"{params.lengthSeconds:.2f}")]
    if describer == "small":
        if SMALL_DESCRIBER not in models.text_encoders:
            raise CapabilityFailedError(
                f"OpenJutsu's ComfyUI does not have the small describer ({SMALL_DESCRIBER}). Install it, "
                "or set the describer back to OpenJutsu's default in Settings.",
                code=OPENJUTSU_UNAVAILABLE,
            )
        fields.append(("describer", SMALL_DESCRIBER))
    if H3_SPEED_LORA in models.loras:
        fields += [("lora", H3_SPEED_LORA), ("lora_strength", "1"), ("lora_speed", "true")]
    uploads = (OpenJutsuUpload("video", video_path), OpenJutsuUpload("picture", character_path))
    return SwapRun(fields=tuple(fields), uploads=uploads)


class CharacterSwapExecutor:
    def __init__(
        self,
        assets: AssetResolver,
        client: Callable[[], OpenJutsuClient | None],
        base_url: Callable[[], str],
        free_gpu: Callable[[], None],
        comfyui_url: Callable[[], str],
        pick_seed: Callable[[int | None], int],
        on_failure: Callable[[str, str], None] = lambda generation_id, message: None,
        describer: Callable[[], str] = lambda: "default",
        clock: Callable[[], float] = time.monotonic,
        release_comfyui: Callable[[str], bool] = lambda when: False,
    ) -> None:
        self._assets = assets
        self._client = client
        self._base_url = base_url
        self._free_gpu = free_gpu
        self._comfyui_url = comfyui_url
        self._describer = describer
        self._clock = clock
        # OSM: frees ComfyUI's models as Settings say ("after_job"). Raises ComfyUIError.
        self._release_comfyui = release_comfyui
        self._pick_seed = pick_seed
        # The queue keeps only an error code; this keeps OpenJutsu's reason for the UI.
        self._on_failure = on_failure

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        require_supported_contract_version(contract_version)
        _params_from_spec(spec)
        _inputs_from_spec(spec)

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        return (VIDEO_OUTPUT_PLAN,)

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome | None:
        try:
            return self._execute(generation, outputs, session)
        except CapabilityFailedError as exc:
            self._on_failure(generation.id, exc.detail)
            raise

    def _execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome | None:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        params = _params_from_spec(generation.spec)
        inputs = _inputs_from_spec(generation.spec)
        output = require_video_output(outputs)
        video = require_existing_asset(
            self._assets, inputs.video.assetId, media_kind="video", unavailable="the source video is no longer available"
        )
        character = require_existing_asset(
            self._assets, inputs.character.assetId, media_kind="image", unavailable="the character photo is no longer available"
        )
        client = self._client()
        if client is None:
            raise CapabilityFailedError("Character Swap is not available in this build.", code=OPENJUTSU_UNAVAILABLE)
        base_url = self._base_url()

        session.set_progress("preparing", 1)
        try:
            run = plan_swap_run(
                params,
                video_path=video.path,
                character_path=character.path,
                seed=self._pick_seed(params.seed),
                models=client.list_models(base_url),
                describer=self._describer(),
            )
        except OpenJutsuError as exc:
            raise CapabilityFailedError(f"{exc} Start OpenJutsu, then try again.", code=OPENJUTSU_UNAVAILABLE) from exc
        session.raise_if_cancelled()
        # OpenJutsu's ComfyUI shares the GPUs, so OSM lets go of its models before H3 loads.
        self._free_gpu()
        session.start_api()
        # From here the job holds the shared generation slot; it must end it, or the queue stalls.
        try:
            self._run(client, base_url, run, output.dest_path, generation.id, session)
        except Exception as exc:
            session.fail(exc.detail if isinstance(exc, CapabilityFailedError) else str(exc))
            raise
        session.set_progress("complete", 100)
        session.complete(output.dest_path)
        return None

    def _run(
        self,
        client: OpenJutsuClient,
        base_url: str,
        run: SwapRun,
        dest_path: str,
        generation_id: str,
        session: JobSession,
    ) -> None:
        session.set_progress("uploading", 3)
        try:
            job = client.submit_job(base_url, run.fields, run.uploads)
        except OpenJutsuError as exc:
            raise CapabilityFailedError(str(exc), code=OPENJUTSU_FAILED) from exc
        logger.info("Character swap %s: OpenJutsu job %s", generation_id, job.id)
        try:
            finished = self._follow(client, base_url, job, session)
            if finished.video_url is None:
                raise CapabilityFailedError("OpenJutsu finished without a video.", code=OPENJUTSU_FAILED)
            session.set_progress("downloading", 97)
            try:
                client.download(base_url, finished.video_url, dest_path)
            except OpenJutsuError as exc:
                raise CapabilityFailedError(str(exc), code=OPENJUTSU_FAILED) from exc
        finally:
            # H3 stays loaded in ComfyUI on both cards. Settings decide whether it stays (fast next swap)
            # or is freed by the add-on or a restart. Never an unload: it copies H3 into RAM first.
            try:
                self._release_comfyui("after_job")
            except ComfyUIError as exc:
                logger.warning("Could not free ComfyUI after a swap: %s", exc)

    def _follow(self, client: OpenJutsuClient, base_url: str, job: OpenJutsuJob, session: JobSession) -> OpenJutsuJob:
        """Wait for the job to end, reporting progress. Cancels it at OpenJutsu when OSM cancels."""
        last_answer = self._clock()
        while True:
            if job.status == "succeeded":
                return job
            if job.status in ("failed", "canceled", "expired"):
                raise CapabilityFailedError(_ended_message(job), code=OPENJUTSU_FAILED)
            _report(session, job, client.latest_progress(base_url, job.id))
            if session.wait_cancelled(POLL_SECONDS):
                client.cancel_job(base_url, job.id)
                raise GenerationCancelledError()
            try:
                job = client.get_job(base_url, job.id)
                last_answer = self._clock()
            except OpenJutsuError as exc:
                if self._clock() - last_answer >= UNANSWERED_LIMIT_SECONDS:
                    client.cancel_job(base_url, job.id)
                    raise CapabilityFailedError(
                        f"{exc} No answer for {UNANSWERED_LIMIT_SECONDS / 60:.0f} minutes.", code=OPENJUTSU_FAILED
                    ) from exc
                logger.info("OpenJutsu job %s: status check failed, retrying (%s)", job.id, exc)


def _report(session: JobSession, job: OpenJutsuJob, progress: OpenJutsuProgress | None) -> None:
    if job.status == "queued":
        session.set_progress("queued", 4)
        return
    if progress is not None and progress.step is not None and progress.steps:
        percent = 10 + round(85 * min(progress.step, progress.steps) / progress.steps)
        session.set_progress("inference", percent, progress.step, progress.steps)
        return
    session.set_progress("inference", 8)


def _ended_message(job: OpenJutsuJob) -> str:
    if job.status == "canceled":
        return "The swap was canceled in OpenJutsu."
    if job.status == "expired":
        return "OpenJutsu no longer knows this job (ComfyUI may have restarted)."
    return job.error or "OpenJutsu could not finish the swap."


def _params_from_spec(spec: Mapping[str, object]) -> CharacterSwapParams:
    return model_from_spec(spec, "params", CharacterSwapParams)


def _inputs_from_spec(spec: Mapping[str, object]) -> CharacterSwapInputs:
    return model_from_spec(spec, "inputs", CharacterSwapInputs)
