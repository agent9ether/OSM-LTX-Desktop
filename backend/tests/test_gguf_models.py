"""Settings > Models > GGUF models: import, cancel, refuse, switch and delete packed GGUF models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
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


# ---- Gemma text encoders: weights-only GGUFs and choosing the encoder in use ---------------------

_GEMMA_CONFIG = json.dumps({"model_type": "gemma4_unified", "from": "installed encoder"})
_ENCODER_LAYER = "model.layers.0.self_attn.q_proj.weight"
_ENCODER_PROJECTION = "text_embedding_projection.video_aggregate_embed.weight"
_CHAT_TEMPLATE = b"{{ messages }}"
_TOKENIZER = b'{"model": "gemma"}'
_ENCODER_Q8_NAME = "gemma4-12b-with-proj-ltx-2.5-Q8_0.osm.safetensors"
_ENCODER_Q4_NAME = "gemma4-12b-with-proj-ltx-2.5-Q4_K.osm.safetensors"


def _i16(data: bytes) -> bytes:
    return b"".join(byte.to_bytes(2, "little", signed=True) for byte in data)


def _install_encoder(test_state: AppHandler, tmp_path: Path) -> Path:
    """The official encoder, packed into the models folder: what a weights-only GGUF borrows from."""
    source = write_gguf(
        tmp_path / "official-encoder.gguf",
        [
            FakeTensor(_ENCODER_LAYER, (4, 256), "Q8_0", random_blocks("Q8_0", 32, seed=11)),
            FakeTensor(_ENCODER_PROJECTION, (2, 32), "Q8_0", random_blocks("Q8_0", 2, seed=12)),
            FakeTensor("hf_asset__chat_template.jinja", (len(_CHAT_TEMPLATE),), "I16", _i16(_CHAT_TEMPLATE)),
            FakeTensor("tokenizer_json", (len(_TOKENIZER),), "I16", _i16(_TOKENIZER)),
        ],
        {"general.architecture": "gemma4", "source.safetensors.gemma_config": _GEMMA_CONFIG},
    )
    family = _family_dir(test_state)
    family.mkdir(parents=True, exist_ok=True)
    return pack.pack_gguf(source, family / _ENCODER_Q8_NAME)


def _weights_only_encoder(tmp_path: Path, *, projection_shape: tuple[int, int] = (2, 32)) -> Path:
    """A fine-tuned encoder GGUF with the same weights layout but no config, tokenizer or templates."""
    folder = tmp_path / "downloads"
    folder.mkdir(exist_ok=True)
    blocks = projection_shape[0] * projection_shape[1] // 32
    return write_gguf(
        folder / "uncensored-encoder.gguf",
        [
            FakeTensor(_ENCODER_LAYER, (4, 256), "Q4_K", random_blocks("Q4_K", 4, seed=13)),
            FakeTensor(_ENCODER_PROJECTION, projection_shape, "Q8_0", random_blocks("Q8_0", blocks, seed=14)),
        ],
        {"general.architecture": "gemma4"},
    )


def test_weights_only_encoder_imports_when_a_matching_encoder_is_installed(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: a Gemma GGUF without its config is refused even though the installed encoder can supply it."""
    _install_encoder(test_state, tmp_path)

    started = _import(client, _weights_only_encoder(tmp_path))

    assert started.status_code == 200, started.text
    listing = _listing(client)
    assert listing["import_progress"]["status"] == "complete"  # type: ignore[index]
    imported = [m for m in listing["models"] if m["file_name"] == _ENCODER_Q4_NAME]  # type: ignore[union-attr,index]
    assert [(m["kind"], m["quant"]) for m in imported] == [("text_encoder", "Q4_K")]


def test_imported_weights_only_encoder_carries_the_config_and_byte_files(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the converted encoder lacks the Gemma config or the tokenizer and template files, so it
    loads and then fails when it encodes a prompt."""
    _install_encoder(test_state, tmp_path)
    assert _import(client, _weights_only_encoder(tmp_path)).status_code == 200

    with safe_open(str(_family_dir(test_state) / _ENCODER_Q4_NAME), framework="pt") as f:
        metadata = f.metadata()
        template = f.get_tensor("hf_asset__chat_template.jinja").numpy().tobytes()
        tokenizer = f.get_tensor("tokenizer_json").numpy().tobytes()
        layer = f.get_tensor(_ENCODER_LAYER)
    assert metadata["gemma_config"] == _GEMMA_CONFIG
    assert (template, tokenizer) == (_CHAT_TEMPLATE, _TOKENIZER)
    # The fine-tune's own weights, not the installed encoder's.
    assert layer.dtype == torch.uint8 and layer.numpy().tobytes() == random_blocks("Q4_K", 4, seed=13)


def test_weights_only_encoder_that_differs_from_the_installed_one_is_refused(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the config of a different model is copied in, giving a broken encoder instead of a refusal."""
    _install_encoder(test_state, tmp_path)

    response = _import(client, _weights_only_encoder(tmp_path, projection_shape=(2, 64)))

    assert response.status_code == 400
    assert response.json()["code"] == "GGUF_NOT_SUPPORTED"
    assert "not the same model" in response.json()["message"]
    assert sorted(p.name for p in _family_dir(test_state).iterdir()) == [_ENCODER_Q8_NAME]


def test_weights_only_encoder_without_an_installed_encoder_is_refused_clearly(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: with nothing to copy the config from, the import crashes or leaves a partial file."""
    response = _import(client, _weights_only_encoder(tmp_path))

    assert response.status_code == 400
    assert response.json()["code"] == "GGUF_NEEDS_TEXT_ENCODER"
    assert "install that encoder first" in response.json()["message"]
    assert _listing(client)["import_progress"] is None
    assert not _family_dir(test_state).exists() or list(_family_dir(test_state).iterdir()) == []


def _two_encoders(client: TestClient, test_state: AppHandler, tmp_path: Path) -> tuple[Path, Path]:
    first = _install_encoder(test_state, tmp_path)
    assert _import(client, _weights_only_encoder(tmp_path)).status_code == 200
    # By name, Q4_K sorts first; the user wants the other one.
    return _family_dir(test_state) / _ENCODER_Q4_NAME, first


def test_chosen_encoder_is_the_one_generations_load(
    client: TestClient, test_state: AppHandler, tmp_path: Path, create_fake_model_files  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
) -> None:
    """Bug: the choice is saved but generations still load the first encoder by name."""
    create_fake_model_files(model_id="ltx-2.5-22b-distilled")
    bf16 = test_state.config.default_models_dir / "ltx-2.5" / "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
    bf16.unlink(missing_ok=True)
    _, chosen = _two_encoders(client, test_state, tmp_path)

    response = client.post("/api/gguf-models/text-encoder", json={"file_name": chosen.name})

    assert response.status_code == 200, response.text
    assert test_state.text.resolve_gemma_root(model_id="ltx-2.5-22b-distilled") == str(chosen)


@pytest.mark.parametrize("file_name", [_PACKED_NAME, "missing.osm.safetensors"])
def test_only_a_listed_text_encoder_can_be_chosen(
    client: TestClient, test_state: AppHandler, tmp_path: Path, file_name: str
) -> None:
    """Bug: a transformer or a missing file is saved as the text encoder and breaks every generation."""
    _install_encoder(test_state, tmp_path)
    assert _import(client, _transformer_gguf(tmp_path)).status_code == 200

    response = client.post("/api/gguf-models/text-encoder", json={"file_name": file_name})

    assert response.status_code == 404
    assert response.json()["code"] == "GGUF_NOT_FOUND"
    assert test_state.state.app_settings.ltx_text_encoder_path == ""


def test_listing_marks_the_chosen_encoder_in_use(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: after a choice the list still shows the first encoder by name as the one in use."""
    first_by_name, chosen = _two_encoders(client, test_state, tmp_path)
    encoders = lambda: {m["file_name"] for m in _listing(client)["models"] if m["in_use"] and m["kind"] == "text_encoder"}  # type: ignore[union-attr,index]  # noqa: E731
    assert encoders() == {first_by_name.name}

    assert client.post("/api/gguf-models/text-encoder", json={"file_name": chosen.name}).status_code == 200

    assert encoders() == {chosen.name}


def test_deleting_the_chosen_encoder_clears_the_choice(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the setting keeps pointing at a deleted encoder, so the next generation fails."""
    _, chosen = _two_encoders(client, test_state, tmp_path)
    assert client.post("/api/gguf-models/text-encoder", json={"file_name": chosen.name}).status_code == 200

    assert client.delete(f"/api/gguf-models/{chosen.name}").status_code == 200

    assert not chosen.exists()
    assert test_state.state.app_settings.ltx_text_encoder_path == ""


def test_encoder_cannot_be_switched_during_a_generation(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: switching mid-generation unloads the models the running job is using."""
    _, chosen = _two_encoders(client, test_state, tmp_path)
    assert test_state.generation.try_reserve_generation_start()
    try:
        response = client.post("/api/gguf-models/text-encoder", json={"file_name": chosen.name})
    finally:
        test_state.generation.release_generation_start_reservation()

    assert response.status_code == 409
    assert response.json()["code"] == "GGUF_IN_USE"
    assert test_state.state.app_settings.ltx_text_encoder_path == ""


def test_changing_the_encoder_setting_unloads_the_loaded_pipeline(
    client: TestClient, test_state: AppHandler, tmp_path: Path
) -> None:
    """Bug: the setting changes but the resident pipeline keeps encoding with the old encoder."""
    _, chosen = _two_encoders(client, test_state, tmp_path)
    _load_video_pipeline(test_state)

    response = client.post("/api/settings", json={"ltxTextEncoderPath": str(chosen)})

    assert response.status_code == 200, response.text
    assert test_state.state.app_settings.ltx_text_encoder_path == str(chosen)
    assert test_state.state.gpu_slot is None
