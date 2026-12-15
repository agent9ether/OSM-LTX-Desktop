"""Convert a GGUF LTX transformer or LTX 2.5 Gemma text encoder into an OSM packed ``.osm.safetensors`` file.

Quantized linear weights inside the repeated layers (``transformer_blocks.`` for the transformer,
``model.layers.`` for the text encoder) keep their GGUF bytes as ``U8`` tensors of shape
``(out_features, row_bytes)``; the ``osm_gguf`` metadata entry records each one's quant type and logical
shape. Every other tensor is written as a float tensor in the dtype the bf16 checkpoint uses: quantized
ones outside the layers (the text embeddings connectors, the token embedding, the LTX projections, all of
which load into models without the GGUF layer swap) are dequantized to bf16.

Transformer: keys gain the ``model.diffusion_model.`` prefix the bf16 checkpoints use, and the GGUF's
``config``/``license``/version metadata is copied so ltx-core reads the same model configuration.

Text encoder: keys stay as they are (the GGUF keeps the bf16 file's names), the original
``gemma_config`` metadata is restored, and the tokenizer and chat-template files the GGUF stores as
``I16`` (one byte per element) are written back as the ``U8`` tensors ltx-core reads. A fine-tuned
Gemma GGUF that carries neither (only the weights) takes both from an installed LTX 2.5 Gemma encoder,
the "donor", but only when every one of its tensors matches the donor's by name and shape.

Usage (from ``backend/``):
    python -m inference.gguf.pack path\\to\\model.gguf [--out path\\to\\model.osm.safetensors]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

import torch

from inference.gguf.dequant import dequantize
from inference.gguf.format import GGUFFile, GGUFTensor, read_gguf
from inference.layout import PACKED_TRANSFORMER_SUFFIX

KEY_PREFIX = "model.diffusion_model."
PACKED_BLOCK_PREFIX = "transformer_blocks."
TEXT_ENCODER_LAYER_PREFIX = "model.layers."
OSM_GGUF_METADATA_KEY = "osm_gguf"
PACKED_SUFFIX = PACKED_TRANSFORMER_SUFFIX
# 2: float tensors follow the bf16 checkpoint's dtypes (bf16, except fp32 modulation tables). Version 1
# kept GGUF's fp32 biases and norms, which a resident (non-streaming) build does not cast.
FORMAT_VERSION = 2
_COPIED_METADATA = ("config", "license", "model_version", "gemma_source_checkpoint")
# The bf16 LTX checkpoints keep only the AdaLN modulation tables in fp32.
_FP32_NAME_MARKER = "scale_shift_table"
# Where text-encoder GGUFs keep the source safetensors' Gemma config.
_GEMMA_CONFIG_SOURCE_KEY = "source.safetensors.gemma_config"
_COPY_CHUNK = 64 * 1024 * 1024
# Dequantize big tensors this many elements at a time: the 1B-element token embedding would
# otherwise need several GiB of float32 temporaries.
_DEQUANT_CHUNK_ELEMS = 32 * 1024 * 1024

PackedKind = Literal["transformer", "text_encoder"]
# Called after each tensor with (bytes written, total bytes). Raising from it stops the pack and
# removes the partial file.
ProgressCallback = Callable[[int, int], None]
OutDtype = Literal["U8", "BF16", "F32"]

_TORCH_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


@dataclass(frozen=True, slots=True)
class GemmaDonor:
    """An installed LTX 2.5 Gemma encoder whose config and byte assets a weights-only GGUF borrows."""

    path: Path
    gemma_config: str
    # Byte files (tokenizer, chat template, configs): every U8 tensor that is not a packed layer.
    assets: dict[str, bytes]
    # Logical weight shapes (a packed layer's quantized shape, not its byte rows), assets excluded.
    shapes: dict[str, tuple[int, ...]]


def read_gemma_donor(path: Path) -> GemmaDonor | None:
    """Read an LTX Gemma safetensors file (bf16 or packed) as a donor, or None if it cannot be one."""
    try:
        with path.open("rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            header = cast(dict[str, Any], json.loads(f.read(header_len)))
            meta = cast(dict[str, str], header.pop("__metadata__", None) or {})
            config = meta.get("gemma_config")
            if config is None:
                return None
            layers: dict[str, list[Any]] = {}
            if OSM_GGUF_METADATA_KEY in meta:
                layers = cast(dict[str, list[Any]], json.loads(meta[OSM_GGUF_METADATA_KEY]).get("layers", {}))
            assets: dict[str, bytes] = {}
            shapes: dict[str, tuple[int, ...]] = {}
            for name, info in header.items():
                entry = cast(dict[str, Any], info)
                packed = layers.get(name.removesuffix(".weight")) if name.endswith(".weight") else None
                if entry["dtype"] == "U8" and packed is None:
                    start, end = cast(list[int], entry["data_offsets"])
                    f.seek(8 + header_len + start)
                    assets[name] = f.read(end - start)
                    continue
                dims: list[Any] = packed[1:] if packed else entry["shape"]
                shapes[name] = tuple(int(d) for d in dims)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not assets or not shapes:
        return None
    return GemmaDonor(path=path, gemma_config=config, assets=assets, shapes=shapes)


def needs_gemma_donor(gguf: GGUFFile) -> bool:
    """A Gemma GGUF that lacks the config (and so the assets) an LTX text encoder needs."""
    architecture = gguf.metadata.get("general.architecture")
    return (
        isinstance(architecture, str)
        and architecture.startswith("gemma")
        and "config" not in gguf.metadata
        and _GEMMA_CONFIG_SOURCE_KEY not in gguf.metadata
    )


def _check_matches_donor(gguf: GGUFFile, donor: GemmaDonor) -> None:
    # Weights only: byte files such as the tokenizer may differ in size between builds.
    ours = {t.name: tuple(t.shape) for t in gguf.tensors if not t.qtype.is_raw}
    missing = sorted(set(donor.shapes) - set(ours))
    extra = sorted(set(ours) - set(donor.shapes))
    resized = sorted(name for name in set(ours) & set(donor.shapes) if ours[name] != donor.shapes[name])
    if not (missing or extra or resized):
        return
    detail = "; ".join(
        f"{label} {len(names)} (e.g. {names[0]})"
        for label, names in (("missing", missing), ("unexpected", extra), ("different size", resized))
        if names
    )
    raise ValueError(
        f"{gguf.path.name} is not the same model as the installed text encoder {donor.path.name}, "
        f"so its configuration cannot be copied: tensors {detail}."
    )


@dataclass(frozen=True, slots=True)
class _Entry:
    key: str
    tensor: GGUFTensor
    dtype: OutDtype
    shape: list[int]

    @property
    def nbytes(self) -> int:
        numel = 1
        for size in self.shape:
            numel *= size
        return numel * {"U8": 1, "BF16": 2, "F32": 4}[self.dtype]


def default_output_path(gguf_path: Path) -> Path:
    return gguf_path.with_name(gguf_path.stem + PACKED_SUFFIX)


def _is_packed_layer_weight(tensor: GGUFTensor, prefix: str) -> bool:
    return (
        not tensor.qtype.is_float
        and not tensor.qtype.is_raw
        and tensor.name.startswith(prefix)
        and tensor.name.endswith(".weight")
        and len(tensor.shape) == 2
    )


def _metadata_string(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def packed_kind(gguf: GGUFFile, donor: GemmaDonor | None = None) -> PackedKind:
    """Which model the GGUF holds. Raises ``ValueError`` for anything OSM cannot pack.

    A weights-only Gemma GGUF counts as a text encoder only with a ``donor`` to complete it.
    """
    if "config" in gguf.metadata:
        return "transformer"
    architecture = gguf.metadata.get("general.architecture")
    if isinstance(architecture, str) and architecture.startswith("gemma") and _GEMMA_CONFIG_SOURCE_KEY in gguf.metadata:
        return "text_encoder"
    if donor is not None and needs_gemma_donor(gguf):
        return "text_encoder"
    raise ValueError(
        f"{gguf.path} is neither an LTX transformer GGUF ('config' metadata) nor an LTX Gemma text "
        f"encoder GGUF ('{_GEMMA_CONFIG_SOURCE_KEY}' metadata)"
    )


def _plan_transformer(gguf: GGUFFile) -> tuple[list[_Entry], dict[str, str], dict[str, list[object]]]:
    entries: list[_Entry] = []
    layers: dict[str, list[object]] = {}
    for tensor in gguf.tensors:
        key = KEY_PREFIX + tensor.name
        if _is_packed_layer_weight(tensor, PACKED_BLOCK_PREFIX):
            entries.append(_Entry(key, tensor, "U8", [tensor.shape[0], tensor.row_bytes]))
            layers[key.removesuffix(".weight")] = [tensor.qtype.name, *tensor.shape]
        elif tensor.qtype.is_raw:
            raise ValueError(f"unexpected {tensor.qtype.name} tensor {tensor.name!r} in a transformer GGUF")
        else:
            dtype: OutDtype = "F32" if _FP32_NAME_MARKER in tensor.name else "BF16"
            entries.append(_Entry(key, tensor, dtype, list(tensor.shape)))
    metadata = {name: _metadata_string(gguf.metadata[name]) for name in _COPIED_METADATA if name in gguf.metadata}
    return entries, metadata, layers


def _plan_text_encoder(
    gguf: GGUFFile, donor: GemmaDonor | None
) -> tuple[list[_Entry], dict[str, str], dict[str, list[object]], list[tuple[str, bytes]]]:
    own_config = gguf.metadata.get(_GEMMA_CONFIG_SOURCE_KEY)
    extras: list[tuple[str, bytes]] = []
    if own_config is not None:
        gemma_config = _metadata_string(own_config)
    else:
        if donor is None:
            raise ValueError(f"{gguf.path.name} has no Gemma config and there is no installed text encoder to copy it from")
        _check_matches_donor(gguf, donor)
        gemma_config = donor.gemma_config
        present = {t.name for t in gguf.tensors}
        extras = [(name, data) for name, data in sorted(donor.assets.items()) if name not in present]
    entries: list[_Entry] = []
    layers: dict[str, list[object]] = {}
    for tensor in gguf.tensors:
        if _is_packed_layer_weight(tensor, TEXT_ENCODER_LAYER_PREFIX):
            entries.append(_Entry(tensor.name, tensor, "U8", [tensor.shape[0], tensor.row_bytes]))
            layers[tensor.name.removesuffix(".weight")] = [tensor.qtype.name, *tensor.shape]
        elif tensor.qtype.is_raw:
            entries.append(_Entry(tensor.name, tensor, "U8", list(tensor.shape)))
        else:
            entries.append(_Entry(tensor.name, tensor, "BF16", list(tensor.shape)))
    # The bf16 text encoder file carries exactly these two metadata entries.
    metadata = {"gemma_config": gemma_config, "format": "pt"}
    return entries, metadata, layers, extras


def _write_converted(src: BinaryIO, dst: BinaryIO, entry: _Entry) -> None:
    """Write ``entry``'s tensor in its output dtype. ``src`` is positioned at its payload."""
    tensor = entry.tensor
    if tensor.qtype.is_raw:
        raw = bytearray(src.read(tensor.nbytes))
        if len(raw) != tensor.nbytes:
            raise ValueError(f"GGUF payload for {tensor.name!r} is truncated")
        if tensor.qtype.name == "I8":
            # Already one byte per element: the signed bytes are the file's bytes.
            dst.write(raw)
            return
        values = torch.frombuffer(raw, dtype=torch.int16) if raw else torch.empty(0, dtype=torch.int16)
        if values.numel() and (values.min().item() < 0 or values.max().item() > 255):
            raise ValueError(f"{tensor.name!r} holds values outside one byte; it is not a byte asset")
        dst.write(values.to(torch.uint8).numpy().tobytes())
        return
    out_dtype = _TORCH_DTYPES[entry.dtype]
    if tensor.qtype.is_float:
        raw = bytearray(src.read(tensor.nbytes))
        if len(raw) != tensor.nbytes:
            raise ValueError(f"GGUF payload for {tensor.name!r} is truncated")
        stored = torch.frombuffer(raw, dtype=_TORCH_DTYPES[tensor.qtype.name])
        dst.write(stored.to(out_dtype).contiguous().view(torch.uint8).numpy().tobytes())
        return
    row_elems = tensor.shape[-1]
    row_bytes = tensor.row_bytes
    rows = tensor.nbytes // row_bytes
    rows_per_chunk = max(1, _DEQUANT_CHUNK_ELEMS // row_elems)
    for first in range(0, rows, rows_per_chunk):
        count = min(rows_per_chunk, rows - first)
        raw = bytearray(src.read(count * row_bytes))
        if len(raw) != count * row_bytes:
            raise ValueError(f"GGUF payload for {tensor.name!r} is truncated")
        values = dequantize(torch.frombuffer(raw, dtype=torch.uint8), tensor.qtype.name, (count, row_elems), out_dtype)
        dst.write(values.contiguous().view(torch.uint8).numpy().tobytes())


def _copy_raw(src: BinaryIO, dst: BinaryIO, nbytes: int, path: Path, name: str) -> None:
    remaining = nbytes
    while remaining:
        chunk = src.read(min(_COPY_CHUNK, remaining))
        if not chunk:
            raise ValueError(f"{path} ended while copying {name!r}")
        dst.write(chunk)
        remaining -= len(chunk)


def _plan(
    gguf: GGUFFile, donor: GemmaDonor | None
) -> tuple[PackedKind, list[_Entry], dict[str, str], dict[str, list[object]], list[tuple[str, bytes]]]:
    kind = packed_kind(gguf, donor)
    extras: list[tuple[str, bytes]] = []
    if kind == "transformer":
        entries, metadata, layers = _plan_transformer(gguf)
    else:
        entries, metadata, layers, extras = _plan_text_encoder(gguf, donor)
    if not layers:
        raise ValueError(f"{gguf.path} has no quantized layer weights to pack")
    return kind, entries, metadata, layers, extras


def packed_payload_bytes(gguf: GGUFFile, donor: GemmaDonor | None = None) -> int:
    """Tensor bytes the packed file will hold (the header adds a few MiB at most)."""
    _, entries, _, _, extras = _plan(gguf, donor)
    return sum(entry.nbytes for entry in entries) + sum(len(data) for _, data in extras)


def pack_gguf(
    gguf_path: Path,
    out_path: Path | None = None,
    *,
    gguf: GGUFFile | None = None,
    on_progress: ProgressCallback | None = None,
    donor: GemmaDonor | None = None,
) -> Path:
    """Write the packed checkpoint next to ``gguf_path`` (or to ``out_path``) and return its path.

    ``gguf`` skips re-reading a header the caller already read. ``donor`` completes a weights-only
    Gemma GGUF (see ``read_gemma_donor``); a GGUF with its own config ignores it.
    """
    gguf = gguf or read_gguf(gguf_path)
    out = out_path or default_output_path(gguf_path)
    kind, entries, metadata, layers, extras = _plan(gguf, donor)

    metadata[OSM_GGUF_METADATA_KEY] = json.dumps(
        {"version": FORMAT_VERSION, "kind": kind, "source": gguf_path.name, "layers": layers}
    )
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for entry in entries:
        header[entry.key] = {"dtype": entry.dtype, "shape": entry.shape, "data_offsets": [offset, offset + entry.nbytes]}
        offset += entry.nbytes
    for name, data in extras:
        header[name] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)

    partial = out.with_name(out.name + ".part")
    written = 0
    try:
        with gguf_path.open("rb") as src, partial.open("wb") as dst:
            dst.write(len(header_bytes).to_bytes(8, "little"))
            dst.write(header_bytes)
            for index, entry in enumerate(entries):
                src.seek(entry.tensor.offset)
                if entry.dtype == "U8" and not entry.tensor.qtype.is_raw:
                    _copy_raw(src, dst, entry.nbytes, gguf_path, entry.tensor.name)
                elif entry.dtype == entry.tensor.qtype.name:
                    _copy_raw(src, dst, entry.nbytes, gguf_path, entry.tensor.name)
                else:
                    _write_converted(src, dst, entry)
                written += entry.nbytes
                if on_progress is not None:
                    on_progress(written, offset)
                elif index % 500 == 0:
                    print(f"  {index + 1}/{len(entries)} tensors", flush=True)
            for _, data in extras:
                dst.write(data)
                written += len(data)
            if extras and on_progress is not None:
                on_progress(written, offset)
            dst.flush()
            os.fsync(dst.fileno())
        expected = 8 + len(header_bytes) + offset
        if partial.stat().st_size != expected:
            raise ValueError(f"packed file is {partial.stat().st_size} bytes, expected {expected}")
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    shutil.move(str(partial), str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = pack_gguf(args.gguf, args.out)
    print(f"Wrote {out} ({out.stat().st_size / 1024**3:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
