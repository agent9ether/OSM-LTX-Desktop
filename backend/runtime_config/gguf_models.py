"""OSM: names and listing of packed GGUF models (``*.osm.safetensors``) in the 2.5 family folder.

A packed file is named ``<checkpoint id>-<quant>.osm.safetensors``. The checkpoint id prefix is what
``model_download_specs`` matches to use the file in place of that checkpoint, so the name decides
whether the file is a transformer or a text encoder. This module does not import torch.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from inference.layout import LTX_2_5_FAMILY_DIR, PACKED_TRANSFORMER_SUFFIX

GgufModelKind = Literal["transformer", "text_encoder"]

TRANSFORMER_CP_ID = "ltx-2.5-22b-distilled"
TEXT_ENCODER_CP_ID = "gemma4-12b-with-proj-ltx-2.5"
CP_ID_BY_KIND: dict[GgufModelKind, str] = {
    "transformer": TRANSFORMER_CP_ID,
    "text_encoder": TEXT_ENCODER_CP_ID,
}

# llama.cpp ``general.file_type`` values (LLAMA_FTYPE_MOSTLY_*) that name a quant mix.
_FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    32: "BF16",
}
_SAFE_QUANT = re.compile(r"^[A-Za-z0-9_]{1,24}$")


@dataclass(frozen=True, slots=True)
class PackedModelFile:
    path: Path
    kind: GgufModelKind
    quant: str
    size_bytes: int


def family_dir(models_dir: Path) -> Path:
    return models_dir / LTX_2_5_FAMILY_DIR


def quant_label(metadata: Mapping[str, object], layer_qtypes: Iterable[str]) -> str:
    """The quant mix name, e.g. ``Q5_K_M``: the GGUF's file type, else its most common layer quant."""
    file_type = metadata.get("general.file_type")
    if isinstance(file_type, int) and file_type in _FILE_TYPE_NAMES:
        return _FILE_TYPE_NAMES[file_type]
    most_common = Counter(layer_qtypes).most_common(1)
    label = most_common[0][0] if most_common else "GGUF"
    return label if _SAFE_QUANT.match(label) else "GGUF"


def packed_file_name(kind: GgufModelKind, quant: str) -> str:
    if not _SAFE_QUANT.match(quant):
        raise ValueError(f"unexpected quant label {quant!r}")
    return f"{CP_ID_BY_KIND[kind]}-{quant}{PACKED_TRANSFORMER_SUFFIX}"


def _parse_name(name: str) -> tuple[GgufModelKind, str] | None:
    if not name.endswith(PACKED_TRANSFORMER_SUFFIX):
        return None
    stem = name[: -len(PACKED_TRANSFORMER_SUFFIX)]
    for kind, cp_id in CP_ID_BY_KIND.items():
        if stem.startswith(cp_id):
            return kind, stem[len(cp_id) :].lstrip("-_") or "GGUF"
    return None


def list_packed_models(models_dir: Path) -> list[PackedModelFile]:
    """Packed transformers and text encoders in the family folder, transformers first."""
    folder = family_dir(models_dir)
    if not folder.is_dir():
        return []
    found: list[PackedModelFile] = []
    for path in sorted(folder.iterdir()):
        parsed = _parse_name(path.name)
        if parsed is None or not path.is_file():
            continue
        kind, quant = parsed
        found.append(PackedModelFile(path=path, kind=kind, quant=quant, size_bytes=path.stat().st_size))
    return sorted(found, key=lambda item: (item.kind != "transformer", item.path.name))


def find_packed_model(models_dir: Path, file_name: str) -> PackedModelFile | None:
    """The listed file called ``file_name``. Any other name (a path, ``..``) finds nothing."""
    return next((item for item in list_packed_models(models_dir) if item.path.name == file_name), None)
