"""The osm_mcp bridge against the real FastAPI app with fake services."""

from __future__ import annotations

import os
import socket
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from app_factory import create_app
from app_handler import AppHandler
from osm_mcp import tools
from osm_mcp.backend import OsmAuthRejected, OsmBackend, OsmError, OsmNotRunning, connect
from osm_mcp.connection import (
    BackendConnection,
    connection_file,
    read_connection_file,
    write_connection_file,
)
from runtime_config.model_download_specs import ALL_LTX_LOCAL_MODEL_IDS
from services.sqlite_store import SqliteStore

# 2 s at 24 fps is 48 frames; A2V floors that to the 8k+1 grid (inference/frame_math.py).
A2V_TWO_SECONDS_FRAMES = 41


@pytest.fixture
def backend(test_state: AppHandler) -> OsmBackend:
    """HTTP works but the queue worker never starts, so jobs stay queued."""
    return OsmBackend(TestClient(create_app(handler=test_state)), "http://testserver")


@pytest.fixture
def running_backend(test_state: AppHandler) -> Iterator[OsmBackend]:
    """The lifespan runs, so the queue executes jobs with the fake executors."""
    with TestClient(create_app(handler=test_state)) as client:
        yield OsmBackend(client, "http://testserver")


@pytest.fixture
def image_file(tmp_path: Path, make_test_image) -> Path:  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
    path = tmp_path / "start.png"
    path.write_bytes(make_test_image().getvalue())  # pyright: ignore[reportUnknownMemberType]
    return path


def _store(test_state: AppHandler) -> SqliteStore:
    return SqliteStore(test_state.config.app_data_dir)


def _imported_images(test_state: AppHandler) -> list[Path]:
    # The asset list endpoint hides fresh uploads, so look at the files themselves.
    return list((test_state.config.app_data_dir / "assets").glob("*.png"))


def test_backend_start_writes_connection_file_and_shutdown_removes_it(test_state: AppHandler) -> None:
    data_dir = test_state.config.app_data_dir
    app = create_app(handler=test_state, auth_token="launch-token", mcp_connection_url="http://127.0.0.1:41964")
    with TestClient(app):
        assert read_connection_file(data_dir) == BackendConnection(
            url="http://127.0.0.1:41964", token="launch-token", pid=os.getpid()
        )
    assert not connection_file(data_dir).exists()


def test_missing_connection_file_reports_app_not_running(tmp_path: Path) -> None:
    with pytest.raises(OsmNotRunning, match="isn't running"):
        connect(tmp_path)


def test_stale_connection_file_with_dead_backend_reports_app_not_running(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = cast(tuple[str, int], probe.getsockname())[1]
    write_connection_file(tmp_path, BackendConnection(url=f"http://127.0.0.1:{dead_port}", token="t", pid=1))
    backend = connect(tmp_path)
    with pytest.raises(OsmNotRunning, match="isn't running"):
        tools.get_status(backend)


def test_wrong_token_is_reported_as_auth_failure_not_app_not_running(
    test_state: AppHandler, tmp_path: Path
) -> None:
    app = create_app(handler=test_state, auth_token="current-launch")
    write_connection_file(tmp_path, BackendConnection(url="http://testserver", token="older-launch", pid=1))
    backend = connect(
        tmp_path,
        make_client=lambda c: TestClient(app, base_url=c.url, headers={"Authorization": f"Bearer {c.token}"}),
    )
    with pytest.raises(OsmAuthRejected, match="restart OSM Desktop"):
        tools.get_status(backend)


def test_generate_video_without_image_queues_text_to_video_with_active_model(
    test_state: AppHandler, backend: OsmBackend, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    for model_id in ALL_LTX_LOCAL_MODEL_IDS:
        create_fake_model_files(model_id=model_id)
    specs = cast(dict[str, object], backend.get("/api/generate/models-specs"))
    first_downloaded = cast(list[dict[str, object]], specs["downloaded_local_models"])[0]["model"]
    # Make a model other than the first downloaded one active, so "first" and "active" differ.
    active_offering: object = None
    for model_id in ALL_LTX_LOCAL_MODEL_IDS:
        test_state.models.set_active_ltx_model(model_id)
        active_offering = cast(dict[str, object], backend.get("/api/generate/models-specs"))["active_offering"]
        if active_offering != first_downloaded:
            break
    assert active_offering is not None and active_offering != first_downloaded

    job = tools.generate_video(backend, prompt="a lighthouse at dusk", duration=5, resolution="540p")

    stored = _store(test_state).get_generation(cast(str, job["id"]))
    assert stored is not None
    assert stored.feature == "text-to-video"
    assert cast(dict[str, object], stored.spec["params"])["model"] == active_offering


def test_generate_video_with_image_path_imports_it_and_queues_image_to_video(
    test_state: AppHandler, backend: OsmBackend, image_file: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(backend, prompt="the light turns on", image_path=str(image_file), resolution="540p")

    stored = _store(test_state).get_generation(cast(str, job["id"]))
    assert stored is not None
    assert stored.feature == "image-to-video"
    start_frame = cast(dict[str, object], cast(dict[str, object], stored.spec["inputs"])["startFrame"])
    asset = cast(dict[str, object], backend.get(f"/api/assets/{start_frame['assetId']}"))
    assert asset["media_kind"] == "image"


def test_generate_video_with_missing_image_file_fails_before_queueing_anything(
    test_state: AppHandler, backend: OsmBackend, image_file: Path, tmp_path: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    # The start image exists, so a bridge that imports files one at a time would import it.
    with pytest.raises(OsmError, match="end_image_path .* does not exist"):
        tools.generate_video(
            backend,
            prompt="x",
            image_path=str(image_file),
            end_image_path=str(tmp_path / "missing.png"),
        )
    assert _store(test_state).list_generations() == []


@pytest.fixture
def voice_file(tmp_path: Path) -> Path:
    """Two seconds of silent 16 kHz mono speech stand-in."""
    path = tmp_path / "line.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 32000)
    return path


def _asset_kind(backend: OsmBackend, ref: object) -> object:
    asset_id = cast(dict[str, object], ref)["assetId"]
    return cast(dict[str, object], backend.get(f"/api/assets/{asset_id}"))["media_kind"]


def test_generate_video_with_audio_and_image_queues_audio_to_video_with_both_imported(
    test_state: AppHandler, backend: OsmBackend, voice_file: Path, image_file: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(
        backend,
        prompt="she says the line",
        image_path=str(image_file),
        audio_path=str(voice_file),
        resolution="540p",
    )

    stored = _store(test_state).get_generation(cast(str, job["id"]))
    assert stored is not None
    assert stored.feature == "audio-to-video"
    inputs = cast(dict[str, object], stored.spec["inputs"])
    assert _asset_kind(backend, inputs["audio"]) == "audio"
    assert _asset_kind(backend, inputs["startFrame"]) == "image"
    # The length follows the 2 s audio, not the tool's default duration of 5 s.
    assert cast(dict[str, object], stored.spec["params"])["numFrames"] == A2V_TWO_SECONDS_FRAMES


def test_generate_video_with_audio_and_prompt_only_queues_audio_to_video_at_16_9(
    test_state: AppHandler, backend: OsmBackend, voice_file: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(backend, prompt="a man talks in a car", audio_path=str(voice_file), resolution="540p")

    stored = _store(test_state).get_generation(cast(str, job["id"]))
    assert stored is not None
    assert stored.feature == "audio-to-video"
    assert "startFrame" not in cast(dict[str, object], stored.spec["inputs"])
    assert cast(dict[str, object], stored.spec["params"])["aspectRatio"] == "16:9"


def test_generate_video_with_missing_audio_file_fails_before_queueing_anything(
    test_state: AppHandler, backend: OsmBackend, image_file: Path, tmp_path: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    with pytest.raises(OsmError, match="audio_path .* does not exist"):
        tools.generate_video(
            backend, prompt="x", image_path=str(image_file), audio_path=str(tmp_path / "missing.wav")
        )
    assert _store(test_state).list_generations() == []
    # The start image exists, so a bridge that imported before checking would have imported it.
    assert _imported_images(test_state) == []


def test_generate_video_refuses_audio_with_end_image_and_queues_nothing(
    test_state: AppHandler, backend: OsmBackend, voice_file: Path, image_file: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    with pytest.raises(OsmError, match="audio_path cannot be combined with end_image_path"):
        tools.generate_video(
            backend,
            prompt="x",
            image_path=str(image_file),
            end_image_path=str(image_file),
            audio_path=str(voice_file),
        )
    assert _store(test_state).list_generations() == []


def test_generate_video_refuses_audio_with_empty_prompt_and_no_image_and_queues_nothing(
    test_state: AppHandler, backend: OsmBackend, voice_file: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    with pytest.raises(OsmError, match="needs a prompt or an image_path"):
        tools.generate_video(backend, prompt="  ", audio_path=str(voice_file))
    assert _store(test_state).list_generations() == []
    assert _imported_images(test_state) == []


def test_get_generation_returns_output_file_paths_when_complete(
    running_backend: OsmBackend, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(running_backend, prompt="waves on rocks", resolution="540p")
    result = tools.wait_for_generation(
        running_backend, cast(str, job["id"]), timeout_seconds=20, max_wait_seconds=20
    )
    assert result["status"] == "succeeded"
    outputs = cast(list[dict[str, object]], tools.get_generation(running_backend, cast(str, job["id"]))["outputs"])
    assert outputs
    assert all(Path(cast(str, output["path"])).is_file() for output in outputs)


def test_failed_generation_reports_its_error_code(
    test_state: AppHandler, backend: OsmBackend, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(backend, prompt="a storm", resolution="540p")
    store = _store(test_state)
    claimed = store.claim_next_queued()
    assert claimed is not None and claimed.id == job["id"]
    store.mark_failed(claimed.id, "EXECUTOR_FAILED", attempt_count=claimed.attempt_count)

    result = tools.get_generation(backend, claimed.id)

    assert result["status"] == "failed"
    assert result["error_code"] == "EXECUTOR_FAILED"


def test_wait_timeout_returns_current_status_and_does_not_cancel_the_job(
    test_state: AppHandler, backend: OsmBackend, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(backend, prompt="clouds", resolution="540p")

    result = tools.wait_for_generation(backend, cast(str, job["id"]), timeout_seconds=0.2, max_wait_seconds=50)

    assert result["finished"] is False
    assert result["status"] == "queued"
    stored = _store(test_state).get_generation(cast(str, job["id"]))
    assert stored is not None and stored.status == "queued"


def test_wait_timeout_above_cap_is_clamped(
    backend: OsmBackend, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    create_fake_model_files()
    job = tools.generate_video(backend, prompt="fog", resolution="540p")
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    result = tools.wait_for_generation(
        backend,
        cast(str, job["id"]),
        timeout_seconds=3600,
        max_wait_seconds=5,
        sleep=fake_sleep,
        clock=lambda: now[0],
    )

    assert result["finished"] is False
    assert now[0] == 5


def test_cancel_unknown_generation_reports_not_found(backend: OsmBackend) -> None:
    with pytest.raises(OsmError, match="No generation with id 'no-such-job'"):
        tools.cancel_generation(backend, "no-such-job")
