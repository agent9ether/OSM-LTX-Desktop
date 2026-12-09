"""Convert a GGUF LTX transformer into an OSM packed ``.osm.safetensors`` checkpoint.

Quantized linear weights under ``transformer_blocks.`` keep their GGUF bytes as ``U8`` tensors of shape
``(out_features, row_bytes)``; the ``osm_gguf`` metadata entry records each one's quant type and logical
shape. Every other tensor is written as a float tensor: quantized ones outside the blocks (for example the
text embeddings connectors, which load into a different model) are dequantized to bf16. Keys gain the
``model.diffusion_model.`` prefix the bf16 checkpoints use, and the GGUF's ``config``/``license``/version
metadata is copied so ltx-core reads the same model configuration.

Usage (from ``backend/``):
    python -m inference.gguf.pack path\\to\\model.gguf [--out path\\to\\model.osm.safetensors]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import BinaryIO

import torch

from inference.gguf.dequant import dequantize
from inference.gguf.format import GGUFTensor, read_gguf
from inference.layout import PACKED_TRANSFORMER_SUFFIX

KEY_PREFIX = "model.diffusion_model."
PACKED_BLOCK_PREFIX = "transformer_blocks."
OSM_GGUF_METADATA_KEY = "osm_gguf"
PACKED_SUFFIX = PACKED_TRANSFORMER_SUFFIX
# 2: float tensors follow the bf16 checkpoint's dtypes (bf16, except fp32 modulation tables). Version 1
# kept GGUF's fp32 biases and norms, which a resident (non-streaming) build does not cast.
FORMAT_VERSION = 2
_COPIED_METADATA = ("config", "license", "model_version", "gemma_source_checkpoint")
# The bf16 LTX checkpoints keep only the AdaLN modulation tables in fp32.
_FP32_NAME_MARKER = "scale_shift_table"
_COPY_CHUNK = 64 * 1024 * 1024


_TORCH_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def _read_as(src: BinaryIO, tensor: GGUFTensor, dtype: torch.dtype) -> torch.Tensor:
    """Read ``tensor``'s payload from ``src`` (already positioned) and convert it to ``dtype``."""
    raw = bytearray(src.read(tensor.nbytes))
    if len(raw) != tensor.nbytes:
        raise ValueError(f"GGUF payload for {tensor.name!r} is truncated")
    if tensor.qtype.is_float:
        stored = torch.frombuffer(raw, dtype=_TORCH_DTYPES[tensor.qtype.name])
        return stored.reshape(tensor.shape).to(dtype)
    packed = torch.frombuffer(raw, dtype=torch.uint8)
    return dequantize(packed, tensor.qtype.name, tensor.shape, dtype)


def default_output_path(gguf_path: Path) -> Path:
    return gguf_path.with_name(gguf_path.stem + PACKED_SUFFIX)


def _keeps_packed(tensor: GGUFTensor) -> bool:
    return (
        not tensor.qtype.is_float
        and tensor.name.startswith(PACKED_BLOCK_PREFIX)
        and tensor.name.endswith(".weight")
        and len(tensor.shape) == 2
    )


def _metadata_string(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def pack_gguf(gguf_path: Path, out_path: Path | None = None) -> Path:
    """Write the packed checkpoint next to ``gguf_path`` (or to ``out_path``) and return its path."""
    gguf = read_gguf(gguf_path)
    out = out_path or default_output_path(gguf_path)
    if "config" not in gguf.metadata:
        raise ValueError(f"{gguf_path} has no 'config' metadata; it is not an LTX transformer GGUF")

    entries: list[tuple[str, GGUFTensor, str, list[int], int]] = []  # key, tensor, dtype, shape, nbytes
    packed_layers: dict[str, list[object]] = {}
    for tensor in gguf.tensors:
        key = KEY_PREFIX + tensor.name
        if _keeps_packed(tensor):
            entries.append((key, tensor, "U8", [tensor.shape[0], tensor.row_bytes], tensor.nbytes))
            packed_layers[key.removesuffix(".weight")] = [tensor.qtype.name, *tensor.shape]
        else:
            numel = 1
            for size in tensor.shape:
                numel *= size
            if _FP32_NAME_MARKER in tensor.name:
                entries.append((key, tensor, "F32", list(tensor.shape), numel * 4))
            else:
                entries.append((key, tensor, "BF16", list(tensor.shape), numel * 2))
    if not packed_layers:
        raise ValueError(f"{gguf_path} has no quantized transformer block weights to pack")

    metadata = {name: _metadata_string(gguf.metadata[name]) for name in _COPIED_METADATA if name in gguf.metadata}
    metadata[OSM_GGUF_METADATA_KEY] = json.dumps(
        {"version": FORMAT_VERSION, "source": gguf_path.name, "layers": packed_layers}
    )
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    for key, _tensor, dtype, shape, nbytes in entries:
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)

    partial = out.with_name(out.name + ".part")
    try:
        with gguf_path.open("rb") as src, partial.open("wb") as dst:
            dst.write(len(header_bytes).to_bytes(8, "little"))
            dst.write(header_bytes)
            for index, (_key, tensor, dtype, _shape, nbytes) in enumerate(entries):
                src.seek(tensor.offset)
                if dtype != "U8" and dtype != tensor.qtype.name:
                    values = _read_as(src, tensor, _TORCH_DTYPES[dtype])
                    dst.write(values.contiguous().view(torch.uint8).numpy().tobytes())
                else:
                    remaining = nbytes
                    while remaining:
                        chunk = src.read(min(_COPY_CHUNK, remaining))
                        if not chunk:
                            raise ValueError(f"{gguf_path} ended while copying {tensor.name!r}")
                        dst.write(chunk)
                        remaining -= len(chunk)
                if index % 500 == 0:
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
