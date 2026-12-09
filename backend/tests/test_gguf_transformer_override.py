"""Tests for the ``ltx_transformer_path`` setting (PipelinesHandler transformer override)."""

from __future__ import annotations

from pathlib import Path

import pytest

from _routes._errors import HTTPError


def _resolve(test_state, model_id: str):  # noqa: ANN001, ANN202
    return test_state.pipelines._resolve_ltx_paths(model_id, gemma_root=None)  # noqa: SLF001


def test_override_replaces_the_2_5_transformer_path(test_state, create_fake_model_files, tmp_path: Path) -> None:
    create_fake_model_files(model_id="ltx-2.5-22b-distilled")
    packed = tmp_path / "custom.osm.safetensors"
    packed.write_bytes(b"x")
    test_state.state.app_settings.ltx_transformer_path = str(packed)

    assert _resolve(test_state, "ltx-2.5-22b-distilled").checkpoint_path == str(packed)


def test_override_is_ignored_for_2_3(test_state, create_fake_model_files, tmp_path: Path) -> None:
    create_fake_model_files(model_id="ltx-2.3-22b-distilled-1.1")
    packed = tmp_path / "custom.osm.safetensors"
    packed.write_bytes(b"x")
    test_state.state.app_settings.ltx_transformer_path = str(packed)

    assert _resolve(test_state, "ltx-2.3-22b-distilled-1.1").checkpoint_path != str(packed)


def test_empty_override_keeps_the_installed_transformer(test_state, create_fake_model_files) -> None:
    create_fake_model_files(model_id="ltx-2.5-22b-distilled")

    path = _resolve(test_state, "ltx-2.5-22b-distilled").checkpoint_path
    assert path.endswith("ltx-2.5-22b-distilled-transformer-bf16.safetensors")


@pytest.mark.parametrize(
    ("name", "create", "message"),
    [
        ("model.safetensors", True, "must be an .osm.safetensors file"),
        ("missing.osm.safetensors", False, "file not found"),
    ],
)
def test_bad_override_is_a_409(
    test_state, create_fake_model_files, tmp_path: Path, name: str, create: bool, message: str
) -> None:
    create_fake_model_files(model_id="ltx-2.5-22b-distilled")
    path = tmp_path / name
    if create:
        path.write_bytes(b"x")
    test_state.state.app_settings.ltx_transformer_path = str(path)

    with pytest.raises(HTTPError) as error:
        _resolve(test_state, "ltx-2.5-22b-distilled")
    assert error.value.status_code == 409
    assert message in error.value.detail
