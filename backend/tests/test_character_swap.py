"""OSM: Character Swap through the user's OpenJutsu app (services/openjutsu)."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
from PIL import Image

from api_types import CharacterSwapParams
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.features.video.character_swap import (
    OPENJUTSU_UNAVAILABLE,
    SMALL_DESCRIBER,
    CharacterSwapExecutor,
    plan_swap_run,
)
from services.features.video.text_to_video import VIDEO_OUTPUT_PLAN
from services.generation_queue.types import OutputAllocation
from services.openjutsu.openjutsu_client import OpenJutsuError, OpenJutsuJob, OpenJutsuModels
from services.records import GenerationRecord
from tests.fakes.generation import FakeJobSession
from tests.fakes.services import H3_TEST_MODEL, H3_TEST_SPEED_LORA, FakeOpenJutsuClient

_ALL_MODELS = OpenJutsuModels(
    models=(H3_TEST_MODEL,), loras=(H3_TEST_SPEED_LORA,), text_encoders=(SMALL_DESCRIBER,)
)


def _fields(
    params: CharacterSwapParams, models: OpenJutsuModels = _ALL_MODELS, describer: str = "default"
) -> dict[str, list[str]]:
    run = plan_swap_run(params, video_path="v.mp4", character_path="c.png", seed=7, models=models, describer=describer)
    grouped: dict[str, list[str]] = {}
    for name, value in run.fields:
        grouped.setdefault(name, []).append(value)
    return grouped


def _write_video(path: Path, frames: int = 8, fps: int = 8) -> Path:
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=None)
    for _ in range(frames):
        writer.append_data(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.close()
    return path


def _write_image(path: Path) -> Path:
    Image.new("RGB", (32, 32), "red").save(path)
    return path


def _asset_id(client, path: Path) -> str:
    response = client.post("/api/assets", json={"path": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _swap_body(video_id: str, character_id: str, **params: object) -> dict[str, object]:
    return {
        "params": {"resolution": "480p", **params},
        "inputs": {"video": {"assetId": video_id}, "character": {"assetId": character_id}},
    }


# --- The form OSM sends ---------------------------------------------------------------------


def test_whole_video_sends_no_part_and_follows_the_mouth_by_default() -> None:
    fields = _fields(CharacterSwapParams(role="a lioness"))
    assert "start" not in fields and "length" not in fields
    assert fields["no_lip_sync"] == ["false"]
    assert fields["mode"] == ["simple"]
    assert fields["role"] == ["a lioness"]
    assert fields["model"] == [H3_TEST_MODEL]
    assert fields["seed"] == ["7"]


def test_a_part_and_lip_sync_off_are_sent_as_openjutsu_reads_them() -> None:
    fields = _fields(CharacterSwapParams(startSeconds=1.5, lengthSeconds=3, keepLipSync=False))
    assert fields["start"] == ["1.50"]
    assert fields["length"] == ["3.00"]
    assert fields["no_lip_sync"] == ["true"]


def test_speed_lora_is_sent_only_when_comfyui_has_it() -> None:
    with_lora = _fields(CharacterSwapParams())
    assert with_lora["lora"] == [H3_TEST_SPEED_LORA]
    assert with_lora["lora_speed"] == ["true"]
    without = _fields(CharacterSwapParams(), OpenJutsuModels(models=(H3_TEST_MODEL,), loras=()))
    assert "lora" not in without and "lora_strength" not in without


def test_missing_h3_model_is_a_clear_refusal() -> None:
    with pytest.raises(CapabilityFailedError) as caught:
        _fields(CharacterSwapParams(), OpenJutsuModels(models=("other.safetensors",), loras=()))
    assert caught.value.code == OPENJUTSU_UNAVAILABLE
    assert H3_TEST_MODEL in caught.value.detail


def test_the_small_describer_is_named_and_the_default_leaves_openjutsu_to_choose() -> None:
    # OpenJutsu sends only its default describer to the remote PC; naming the 4B keeps it here.
    assert "describer" not in _fields(CharacterSwapParams())
    assert _fields(CharacterSwapParams(), describer="small")["describer"] == [SMALL_DESCRIBER]


def test_the_small_describer_must_be_installed() -> None:
    without = OpenJutsuModels(models=(H3_TEST_MODEL,), loras=(), text_encoders=())
    with pytest.raises(CapabilityFailedError) as caught:
        _fields(CharacterSwapParams(), without, describer="small")
    assert caught.value.code == OPENJUTSU_UNAVAILABLE
    assert SMALL_DESCRIBER in caught.value.detail


# --- Creating a swap ----------------------------------------------------------------------------


def test_create_queues_a_swap_of_a_video_and_a_photo(client, tmp_path: Path) -> None:
    video = _asset_id(client, _write_video(tmp_path / "clip.mp4"))
    photo = _asset_id(client, _write_image(tmp_path / "lion.png"))
    response = client.post("/api/generations/character-swap", json=_swap_body(video, photo, role="a lioness"))
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["feature"] == "character-swap"
    assert created["status"] == "queued"
    assert created["spec"]["params"]["role"] == "a lioness"


def test_create_refuses_a_part_shorter_than_two_seconds(client, tmp_path: Path) -> None:
    video = _asset_id(client, _write_video(tmp_path / "clip.mp4", frames=40))
    photo = _asset_id(client, _write_image(tmp_path / "lion.png"))
    response = client.post("/api/generations/character-swap", json=_swap_body(video, photo, lengthSeconds=1.5))
    assert response.status_code == 422


def test_create_refuses_a_part_past_the_end_of_the_video(client, tmp_path: Path) -> None:
    # 8 frames at 8 fps: a one second video.
    video = _asset_id(client, _write_video(tmp_path / "clip.mp4"))
    photo = _asset_id(client, _write_image(tmp_path / "lion.png"))
    response = client.post("/api/generations/character-swap", json=_swap_body(video, photo, lengthSeconds=2))
    assert response.status_code == 422
    assert "past the end" in response.text


def test_create_refuses_an_image_in_the_video_slot(client, tmp_path: Path) -> None:
    photo = _asset_id(client, _write_image(tmp_path / "lion.png"))
    response = client.post("/api/generations/character-swap", json=_swap_body(photo, photo))
    assert response.status_code == 422


# --- Running a swap -----------------------------------------------------------------------------


class _Run:
    """One executor run against the fake OpenJutsu, with the order of GPU frees and calls."""

    def __init__(self, client, test_state, tmp_path: Path, fake: FakeOpenJutsuClient, step_seconds: float = 0) -> None:
        self.fake = fake
        # A clock that moves step_seconds every time the executor reads it.
        self.now = 0.0

        def clock() -> float:
            self.now += step_seconds
            return self.now

        self.failures: list[tuple[str, str]] = []
        # What the swap asked for to free ComfyUI afterwards (OSM: never an unload; Settings decide).
        self.released: list[str] = []
        self.output = tmp_path / "out.mp4"
        video = _asset_id(client, _write_video(tmp_path / "clip.mp4"))
        photo = _asset_id(client, _write_image(tmp_path / "lion.png"))
        self.spec = _swap_body(video, photo)
        self.executor = CharacterSwapExecutor(
            test_state._store,  # pyright: ignore[reportPrivateUsage]
            client=lambda: fake,
            base_url=lambda: "http://openjutsu.test",
            free_gpu=lambda: fake.calls.append("free_osm_gpu"),
            comfyui_url=lambda: "http://comfy.test",
            pick_seed=lambda seed: 7 if seed is None else seed,
            on_failure=lambda generation_id, message: self.failures.append((generation_id, message)),
            clock=clock,
            release_comfyui=lambda when: (self.released.append(when), False)[1],
        )

    def execute(self, session: FakeJobSession) -> None:
        record = _record("swap-1", self.spec)
        allocation = OutputAllocation(plan=VIDEO_OUTPUT_PLAN, asset_id="out", dest_path=str(self.output))
        self.executor.execute(record, (allocation,), session)


def _record(generation_id: str, spec: dict[str, object]) -> GenerationRecord:
    return GenerationRecord(
        id=generation_id,
        feature="character-swap",
        contract_version=1,
        status="running",
        spec=spec,  # pyright: ignore[reportArgumentType]
        created_at=0,
        queued_at=0,
        attempt_count=1,
        outputs=(),
    )


def _job(status: str, **fields: object) -> OpenJutsuJob:
    return OpenJutsuJob(
        id="oj-1",
        status=status,
        queue_position=None,
        error=str(fields["error"]) if "error" in fields else None,
        video_url=str(fields["video_url"]) if "video_url" in fields else None,
    )


def test_a_finished_swap_downloads_the_video_after_freeing_the_gpus(client, test_state, tmp_path: Path) -> None:
    fake = FakeOpenJutsuClient()
    fake.job_states = [_job("running"), _job("succeeded", video_url="/api/jobs/oj-1/outputs/v")]
    run = _Run(client, test_state, tmp_path, fake)
    run.execute(FakeJobSession())
    assert run.output.read_bytes() == b"swapped video"
    assert fake.downloaded == [("/api/jobs/oj-1/outputs/v", str(run.output))]
    # OSM lets go of its models before H3 loads. Afterwards ComfyUI is released as Settings say,
    # never by an unload, which copies H3 into RAM first.
    assert fake.calls.index("free_osm_gpu") < fake.calls.index("submit_job")
    assert run.released == ["after_job"]
    assert fake.freed == []


def test_an_openjutsu_failure_keeps_its_reason_for_the_app(client, test_state, tmp_path: Path) -> None:
    fake = FakeOpenJutsuClient()
    fake.job_states = [_job("failed", error="Remote Qwen3-VL failed")]
    run = _Run(client, test_state, tmp_path, fake)
    with pytest.raises(CapabilityFailedError):
        run.execute(FakeJobSession())
    assert run.failures == [("swap-1", "Remote Qwen3-VL failed")]
    assert run.released == ["after_job"]
    assert fake.freed == []
    assert not run.output.exists()


def test_the_failure_endpoint_returns_the_kept_reason(client, test_state) -> None:
    test_state.openjutsu.record_failure("swap-9", "ComfyUI ran out of memory")
    assert client.get("/api/openjutsu/failures/swap-9").json() == {"message": "ComfyUI ran out of memory"}
    assert client.get("/api/openjutsu/failures/other").json() == {"message": None}


def test_cancel_in_osm_cancels_the_job_in_openjutsu(client, test_state, tmp_path: Path) -> None:
    fake = FakeOpenJutsuClient()
    fake.job_states = [_job("running")]
    run = _Run(client, test_state, tmp_path, fake)
    with pytest.raises(GenerationCancelledError):
        run.execute(_CancelAfterSubmit(fake))
    assert fake.cancelled == ["oj-1"]
    assert run.released == ["after_job"]
    assert fake.freed == []


def test_a_slow_status_check_is_retried_instead_of_failing_the_swap(client, test_state, tmp_path: Path) -> None:
    # Bug seen live: ComfyUI answered slowly while rendering, one check timed out, and OSM dropped a
    # healthy swap that went on running in ComfyUI.
    fake = FakeOpenJutsuClient()
    timeout = OpenJutsuError("OpenJutsu is not reachable at http://127.0.0.1:5190.")
    fake.job_states = [timeout, timeout, _job("succeeded", video_url="/api/jobs/oj-1/outputs/v")]
    run = _Run(client, test_state, tmp_path, fake, step_seconds=30)
    run.execute(FakeJobSession())
    assert run.output.read_bytes() == b"swapped video"
    assert fake.cancelled == []


def test_ten_minutes_without_an_answer_fails_the_swap_and_cancels_it(client, test_state, tmp_path: Path) -> None:
    fake = FakeOpenJutsuClient()
    fake.job_states = [OpenJutsuError("OpenJutsu is not reachable at http://127.0.0.1:5190.")]
    run = _Run(client, test_state, tmp_path, fake, step_seconds=200)
    with pytest.raises(CapabilityFailedError) as caught:
        run.execute(FakeJobSession())
    assert "No answer for 10 minutes" in caught.value.detail
    assert fake.cancelled == ["oj-1"]


class _SlotSession(FakeJobSession):
    """Records how the job ends its hold on the shared generation slot."""

    def __init__(self) -> None:
        super().__init__("swap-1")
        self.ended: list[str] = []

    def complete(self, result: str | list[str] | None) -> None:
        self.ended.append(f"complete:{result}")

    def fail(self, error: str) -> None:
        self.ended.append(f"fail:{error}")


def test_a_finished_swap_releases_the_shared_slot(client, test_state, tmp_path: Path) -> None:
    # Bug seen live: a swap that never ended its slot left the queue unable to start the next job.
    fake = FakeOpenJutsuClient()
    run = _Run(client, test_state, tmp_path, fake)
    session = _SlotSession()
    run.execute(session)
    assert session.ended == [f"complete:{run.output}"]


def test_a_failed_swap_releases_the_shared_slot(client, test_state, tmp_path: Path) -> None:
    fake = FakeOpenJutsuClient()
    fake.job_states = [_job("failed", error="Remote Qwen3-VL failed")]
    run = _Run(client, test_state, tmp_path, fake)
    session = _SlotSession()
    with pytest.raises(CapabilityFailedError):
        run.execute(session)
    assert session.ended == ["fail:Remote Qwen3-VL failed"]


class _CancelAfterSubmit(FakeJobSession):
    """Not cancelled until the job reaches OpenJutsu, as when the user cancels a running swap."""

    def __init__(self, fake: FakeOpenJutsuClient) -> None:
        super().__init__("swap-1")
        self._fake = fake

    def raise_if_cancelled(self) -> None:
        return None

    def wait_cancelled(self, timeout: float) -> bool:
        return "submit_job" in self._fake.calls


# --- Status -------------------------------------------------------------------------------------


def test_status_reports_an_unreachable_openjutsu(client, fake_services) -> None:
    fake_services.openjutsu_client.unreachable = "OpenJutsu is not reachable at http://127.0.0.1:5190."
    status = client.get("/api/openjutsu/status").json()
    assert status["reachable"] is False
    assert "not reachable" in status["error"]


def test_status_reports_a_comfyui_without_the_h3_model(client, fake_services) -> None:
    fake_services.openjutsu_client.models = OpenJutsuModels(models=("other.safetensors",), loras=())
    status = client.get("/api/openjutsu/status").json()
    assert status["reachable"] is False
    assert H3_TEST_MODEL in status["error"]


def test_status_reports_ready(client) -> None:
    status = client.get("/api/openjutsu/status").json()
    assert status == {"url": "http://127.0.0.1:5190", "reachable": True, "error": None}
