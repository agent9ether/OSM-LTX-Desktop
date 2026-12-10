"""Settings > Models > GGUF models: import, cancel, refuse, switch and delete packed GGUF models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from app_handler import AppHandler
from inference.gguf import pack
from state.app_state_types import GpuSlot, VideoPipelineState
from tests.fakes.services import FakeFastVideoPipeline
from tests.gguf_helpers import FakeTensor, f32_tensor_bytes, random_blocks, write_gguf

_LAYER = FakeTensor("transformer_blocks.0.attn1.to_q.weight", (4, 64), "Q8_0", random_blocks("Q8_0", 8, seed=1))
_LAYER_2 = FakeTensor("transformer_blocks.0.attn1.to_k.weight", (4, 64), "Q8_0", random_blocks("Q8_0", 8, seed=2))
_BIAS = FakeTensor("transformer_blocks.0.attn1.to_q.bias", (4,), "F32", f32_tensor_bytes([0.5, -1.0, 2.0, 0.25]))
# general.file_type 7 is llama.cpp's Q8_0 mix.
_METADATA: dict[str, str | int] = {
    "config": json.dumps({"transformer": {"num_layers": 1}}),
    "license": "test-license",
    "model_version": "2.5.0",
    "general.architecture": "ltxv",
    "general.file_type": 7,
}
_PACKED_NAME = "ltx-2.5-22b-distilled-Q8_0.osm.safetensors"


def _transformer_gguf(tmp_path: Path, *, model_version: str = "2.5.0") -> Path:
    folder = tmp_path / "downloads"
    folder.mkdir(exist_ok=True)
    return write_gguf(
        folder / f"ltx-{model_version}-transformer.gguf",
        [_LAYER, _LAYER_2, _BIAS],
        {**_METADATA, "model_version": model_version},
    )


def _family_dir(test_state: AppHandler) -> Path:
    return test_state.config.default_models_dir / "ltx-2.5"


def _import(client: TestClient, gguf: Path):  # noqa: ANN202
    return client.post("/api/gguf-models/import", json={"gguf_path": str(gguf)})


def _listing(client: TestClient) -> dict[str, object]:
    response = client.get("/api/gguf-models")
    assert response.status_code == 200, response.text
    return response.json()


def _load_video_pipeline(test_state: AppHandler) -> None:
    test_state.state.gpu_slot = GpuSlot(
        active_pipeline=VideoPipelineState(
            pipeline=FakeFastVideoPipeline(),
            is_compiled=False,
            ltx_model_id="ltx-2.5-22b-distilled",
            loading_mode="full_models_loading",
        ),
    )


def test_imported_transformer_is_listed_under_the_name_the_app_loads(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the converted file lands under a name or folder the model resolver never looks at."""
    started = _import(client, _transformer_gguf(tmp_path))
    assert started.status_code == 200, started.text
    assert started.json()["file_name"] == _PACKED_NAME

    listing = _listing(client)
    assert listing["import_progress"]["status"] == "complete"  # type: ignore[index]
    (model,) = listing["models"]  # type: ignore[misc]
    assert (model["file_name"], model["kind"], model["quant"]) == (_PACKED_NAME, "transformer", "Q8_0")
    assert Path(model["path"]) == _family_dir(test_state) / _PACKED_NAME
    # With no bf16 transformer and no override, the resolver picks this file, so it is in use.
    assert model["in_use"] is True


def test_cancelled_import_leaves_no_model_file(
    client: TestClient, test_state: AppHandler, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: a cancelled conversion leaves a half-written file that shows up (and loads) as a model."""
    real_copy = pack._copy_raw  # pyright: ignore[reportPrivateUsage]

    def copy_then_cancel(*args: object, **kwargs: object) -> None:
        # The user presses Cancel while the first tensor is being copied.
        test_state.gguf_models.cancel_import()
        real_copy(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pack, "_copy_raw", copy_then_cancel)
    assert _import(client, _transformer_gguf(tmp_path)).status_code == 200

    listing = _listing(client)
    assert listing["import_progress"]["status"] == "cancelled"  # type: ignore[index]
    assert listing["models"] == []
    assert list(_family_dir(test_state).iterdir()) == []


def test_ltx_2_3_gguf_is_refused_without_writing_anything(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: a GGUF of a model OSM cannot run is converted and then breaks generation."""
    response = _import(client, _transformer_gguf(tmp_path, model_version="2.3.0"))

    assert response.status_code == 400
    assert response.json()["code"] == "GGUF_NOT_SUPPORTED"
    assert _listing(client)["import_progress"] is None
    assert not _family_dir(test_state).exists() or list(_family_dir(test_state).iterdir()) == []


def test_second_import_of_the_same_model_keeps_the_existing_file(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: importing a model again overwrites the working converted file."""
    gguf = _transformer_gguf(tmp_path)
    assert _import(client, gguf).status_code == 200
    target = _family_dir(test_state) / _PACKED_NAME
    target.write_bytes(target.read_bytes() + b"marker")
    before = target.read_bytes()

    again = _import(client, gguf)

    assert again.status_code == 409
    assert again.json()["code"] == "GGUF_ALREADY_IMPORTED"
    assert target.read_bytes() == before


def test_use_switches_the_transformer_and_unloads_the_loaded_one(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the choice is saved but the resident pipeline keeps generating with the old transformer."""
    assert _import(client, _transformer_gguf(tmp_path)).status_code == 200
    family = _family_dir(test_state)
    other = family / "ltx-2.5-22b-distilled-Q4_K_M.osm.safetensors"
    shutil.copyfile(family / _PACKED_NAME, other)
    _load_video_pipeline(test_state)

    response = client.post("/api/gguf-models/transformer", json={"file_name": other.name})

    assert response.status_code == 200, response.text
    assert test_state.state.app_settings.ltx_transformer_path == str(other)
    assert test_state.state.gpu_slot is None
    in_use = {m["file_name"] for m in _listing(client)["models"] if m["in_use"]}  # type: ignore[union-attr,index]
    assert in_use == {other.name}


def test_delete_stays_inside_the_folder_and_clears_a_deleted_override(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: a crafted name deletes a file outside the models folder, or the setting keeps pointing
    at a deleted transformer so every generation fails."""
    assert _import(client, _transformer_gguf(tmp_path)).status_code == 200
    family = _family_dir(test_state)
    outside = family.parent / _PACKED_NAME
    outside.write_bytes(b"not in the family folder")
    assert client.post("/api/gguf-models/transformer", json={"file_name": _PACKED_NAME}).status_code == 200

    escaped = client.delete("/api/gguf-models/" + "..%5C" + _PACKED_NAME)
    assert escaped.status_code == 404
    assert outside.exists()

    deleted = client.delete(f"/api/gguf-models/{_PACKED_NAME}")
    assert deleted.status_code == 200, deleted.text
    assert not (family / _PACKED_NAME).exists()
    assert outside.exists()
    assert test_state.state.app_settings.ltx_transformer_path == ""


def test_import_is_refused_when_the_drive_lacks_room(
    client: TestClient, test_state: AppHandler, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug: an import starts on a nearly full drive and fills it partway through."""
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(total=10**12, used=10**12, free=10**6))

    response = _import(client, _transformer_gguf(tmp_path))

    assert response.status_code == 507
    assert response.json()["code"] == "GGUF_NO_SPACE"
    assert _listing(client)["import_progress"] is None
    assert list(_family_dir(test_state).iterdir()) == []
