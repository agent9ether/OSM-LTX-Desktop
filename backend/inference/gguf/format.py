"""Read GGUF headers: metadata, tensor names, shapes, quant types and payload offsets.

Only the header is parsed; payloads are read later by byte range. Shapes are returned in PyTorch order
(GGUF lists the fastest-varying dimension first, so the order is reversed).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32


@dataclass(frozen=True, slots=True)
class QuantType:
    """A GGML storage type: ``block_elems`` values stored in ``block_bytes`` bytes."""

    name: str
    block_elems: int
    block_bytes: int

    @property
    def is_float(self) -> bool:
        return self.name in ("F32", "F16", "BF16")

    @property
    def is_raw(self) -> bool:
        """Plain integers, not numbers to dequantize. Text-encoder GGUFs store tokenizer files this way."""
        return self.name in ("I8", "I16")


# GGML type ids (ggml.h). Only the types OSM can read or dequantize are listed.
QUANT_TYPES: dict[int, QuantType] = {
    0: QuantType("F32", 1, 4),
    1: QuantType("F16", 1, 2),
    8: QuantType("Q8_0", 32, 34),
    12: QuantType("Q4_K", 256, 144),
    13: QuantType("Q5_K", 256, 176),
    14: QuantType("Q6_K", 256, 210),
    # One byte value per element: how GGUF text encoders embed tokenizer and chat-template files.
    # The official LTX GGUFs widen each byte to I16; some community ones store the bytes as I8.
    24: QuantType("I8", 1, 1),
    25: QuantType("I16", 1, 2),
    30: QuantType("BF16", 1, 2),
}
QUANT_TYPES_BY_NAME: dict[str, QuantType] = {q.name: q for q in QUANT_TYPES.values()}


@dataclass(frozen=True, slots=True)
class GGUFTensor:
    name: str
    shape: tuple[int, ...]  # PyTorch order
    qtype: QuantType
    offset: int  # absolute file offset of the payload
    nbytes: int

    @property
    def row_bytes(self) -> int:
        """Bytes per stored row (the last PyTorch dimension)."""
        return self.shape[-1] // self.qtype.block_elems * self.qtype.block_bytes


@dataclass(frozen=True, slots=True)
class GGUFFile:
    path: Path
    metadata: dict[str, object]
    tensors: tuple[GGUFTensor, ...]


class _Reader:
    def __init__(self, handle: BinaryIO) -> None:
        self._h = handle

    def unpack(self, fmt: str) -> int | float | bool:
        size = struct.calcsize("<" + fmt)
        data = self._h.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        value: int | float | bool = struct.unpack("<" + fmt, data)[0]
        return value

    def u32(self) -> int:
        return int(self.unpack("I"))

    def u64(self) -> int:
        return int(self.unpack("Q"))

    def string(self) -> str:
        length = self.u64()
        return self._h.read(length).decode("utf-8", "replace")

    def value(self, value_type: int) -> object:
        scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if value_type in scalars:
            return self.unpack(scalars[value_type])
        if value_type == 8:
            return self.string()
        if value_type == 9:
            element_type = self.u32()
            count = self.u64()
            return [self.value(element_type) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata value type {value_type}")


def read_gguf(path: Path) -> GGUFFile:
    """Parse ``path``'s GGUF header. Raises ``ValueError`` for unsupported files or tensor types."""
    with path.open("rb") as handle:
        if handle.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        reader = _Reader(handle)
        version = reader.u32()
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version} in {path}")
        tensor_count = reader.u64()
        kv_count = reader.u64()
        metadata: dict[str, object] = {}
        for _ in range(kv_count):
            key = reader.string()
            metadata[key] = reader.value(reader.u32())
        raw: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name = reader.string()
            dims = tuple(reader.u64() for _ in range(reader.u32()))
            type_id = reader.u32()
            offset = reader.u64()
            raw.append((name, tuple(reversed(dims)), type_id, offset))
        header_end = handle.tell()

    alignment_value = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    alignment = alignment_value if isinstance(alignment_value, int) and alignment_value > 0 else DEFAULT_ALIGNMENT
    data_start = (header_end + alignment - 1) // alignment * alignment
    file_size = path.stat().st_size
    tensors: list[GGUFTensor] = []
    for name, shape, type_id, offset in raw:
        qtype = QUANT_TYPES.get(type_id)
        if qtype is None:
            supported = ", ".join(q.name for q in QUANT_TYPES.values())
            raise ValueError(f"{name!r} uses GGML type {type_id}, which OSM cannot read (supported: {supported})")
        if not shape or shape[-1] % qtype.block_elems:
            raise ValueError(f"{name!r} row length {shape[-1] if shape else 0} is not a multiple of its block size")
        rows = math.prod(shape[:-1])
        nbytes = rows * (shape[-1] // qtype.block_elems) * qtype.block_bytes
        start = data_start + offset
        if start + nbytes > file_size:
            raise ValueError(f"{name!r} extends past the end of {path}")
        tensors.append(GGUFTensor(name, shape, qtype, start, nbytes))
    return GGUFFile(path, metadata, tuple(tensors))
