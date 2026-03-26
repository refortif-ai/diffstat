"""Memory-safe lazy loading for safetensor model directories."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open


@dataclass
class TensorMeta:
    """Metadata for a single tensor (no data loaded)."""
    name: str
    shape: tuple[int, ...]
    dtype: str          # safetensors dtype string: F32, BF16, F16, etc.
    shard_file: str     # absolute path to the .safetensors file containing this tensor


class ModelHandle:
    """Wraps a safetensors model directory with lazy per-tensor loading.

    On init, only parses file headers to get tensor names, shapes, and dtypes.
    No tensor data is loaded into RAM until explicitly requested.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._meta: dict[str, TensorMeta] = {}
        self._parse_all_headers()

    @property
    def name(self) -> str:
        return self.path.name

    def tensor_names(self) -> list[str]:
        return list(self._meta.keys())

    def get_meta(self, name: str) -> TensorMeta:
        return self._meta[name]

    def has_tensor(self, name: str) -> bool:
        return name in self._meta

    def load_tensor(self, name: str) -> torch.Tensor:
        """Load a single tensor on demand. Caller is responsible for freeing it."""
        meta = self._meta[name]
        with safe_open(meta.shard_file, framework="pt") as f:
            return f.get_tensor(name)

    def _parse_all_headers(self) -> None:
        p = self.path
        index_file = p / "model.safetensors.index.json"
        single_file = p / "model.safetensors"

        if p.is_file() and p.suffix == ".safetensors":
            self._parse_single(p)
        elif index_file.is_file():
            self._parse_sharded(index_file)
        elif single_file.is_file():
            self._parse_single(single_file)
        else:
            # Fall back: find any .safetensors files in directory
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No safetensors files found in {p}")
            for sf in st_files:
                self._parse_single(sf)

    def _parse_single(self, file_path: Path) -> None:
        header = self._read_header(file_path)
        fp = str(file_path)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            self._meta[name] = TensorMeta(
                name=name,
                shape=tuple(meta["shape"]),
                dtype=meta["dtype"],
                shard_file=fp,
            )

    def _parse_sharded(self, index_path: Path) -> None:
        with open(index_path) as f:
            index_data = json.load(f)
        weight_map: dict[str, str] = index_data["weight_map"]
        shard_dir = index_path.parent

        # Read headers from each unique shard
        shard_headers: dict[str, dict] = {}
        for shard_file in set(weight_map.values()):
            shard_path = shard_dir / shard_file
            shard_headers[shard_file] = self._read_header(shard_path)

        for tensor_name, shard_file in weight_map.items():
            meta = shard_headers[shard_file].get(tensor_name, {})
            self._meta[tensor_name] = TensorMeta(
                name=tensor_name,
                shape=tuple(meta.get("shape", ())),
                dtype=meta.get("dtype", "F32"),
                shard_file=str(shard_dir / shard_file),
            )

    @staticmethod
    def _read_header(file_path: Path) -> dict:
        """Read the JSON header from a safetensors file without loading data."""
        with open(file_path, "rb") as fp:
            header_size = int.from_bytes(fp.read(8), "little")
            header = json.loads(fp.read(header_size))
        return header
