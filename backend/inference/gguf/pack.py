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
``I16`` (one byte per element) are written back as the ``U8`` tensors ltx-core reads.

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
from typing import BinaryIO, Literal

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


def packed_kind(gguf: GGUFFile) -> PackedKind:
    """Which model the GGUF holds. Raises ``ValueError`` for anything OSM cannot pack."""
    if "config" in gguf.metadata:
        return "transformer"
    architecture = gguf.metadata.get("general.architecture")
    if isinstance(architecture, str) and architecture.startswith("gemma") and _GEMMA_CONFIG_SOURCE_KEY in gguf.metadata:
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


def _plan_text_encoder(gguf: GGUFFile) -> tuple[list[_Entry], dict[str, str], dict[str, list[object]]]:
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
    metadata = {"gemma_config": _metadata_string(gguf.metadata[_GEMMA_CONFIG_SOURCE_KEY]), "format": "pt"}
    return entries, metadata, layers


def _write_converted(src: BinaryIO, dst: BinaryIO, entry: _Entry) -> None:
    """Write ``entry``'s tensor in its output dtype. ``src`` is positioned at its payload."""
    tensor = entry.tensor
    if tensor.qtype.is_raw:
        raw = bytearray(src.read(tensor.nbytes))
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


def _plan(gguf: GGUFFile) -> tuple[PackedKind, list[_Entry], dict[str, str], dict[str, list[object]]]:
    kind = packed_kind(gguf)
    entries, metadata, layers = _plan_transformer(gguf) if kind == "transformer" else _plan_text_encoder(gguf)
    if not layers:
        raise ValueError(f"{gguf.path} has no quantized layer weights to pack")
    return kind, entries, metadata, layers


def packed_payload_bytes(gguf: GGUFFile) -> int:
    """Tensor bytes the packed file will hold (the header adds a few MiB at most)."""
    _, entries, _, _ = _plan(gguf)
    return sum(entry.nbytes for entry in entries)


def pack_gguf(
    gguf_path: Path,
    out_path: Path | None = None,
    *,
    gguf: GGUFFile | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Write the packed checkpoint next to ``gguf_path`` (or to ``out_path``) and return its path.

    ``gguf`` skips re-reading a header the caller already read.
    """
    gguf = gguf or read_gguf(gguf_path)
    out = out_path or default_output_path(gguf_path)
    kind, entries, metadata, layers = _plan(gguf)

    metadata[OSM_GGUF_METADATA_KEY] = json.dumps(
        {"version": FORMAT_VERSION, "kind": kind, "source": gguf_path.name, "layers": layers}
    )
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for entry in entries:
        header[entry.key] = {"dtype": entry.dtype, "shape": entry.shape, "data_offsets": [offset, offset + entry.nbytes]}
        offset += entry.nbytes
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
