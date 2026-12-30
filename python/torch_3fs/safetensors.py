# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import struct
import sys
import warnings
from collections.abc import Mapping
from typing import Any

import torch

from . import _torch_3fs
from ._torch_3fs import EngineConfig

_MAX_HEADER_BYTES = 100 * 1024 * 1024


def _build_dtype_tables() -> tuple[dict[torch.dtype, str], dict[str, tuple[torch.dtype, int]]]:
    table: list[tuple[str, str, int]] = [
        ("BOOL", "bool", 1),
        ("U8", "uint8", 1),
        ("I8", "int8", 1),
        ("I16", "int16", 2),
        ("U16", "uint16", 2),
        ("F16", "float16", 2),
        ("BF16", "bfloat16", 2),
        ("I32", "int32", 4),
        ("U32", "uint32", 4),
        ("F32", "float32", 4),
        ("F64", "float64", 8),
        ("I64", "int64", 8),
        ("U64", "uint64", 8),
        ("F8_E4M3", "float8_e4m3fn", 1),
        ("F8_E5M2", "float8_e5m2", 1),
    ]
    to_st: dict[torch.dtype, str] = {}
    from_st: dict[str, tuple[torch.dtype, int]] = {}
    for st_name, torch_name, itemsize in table:
        dtype = getattr(torch, torch_name, None)
        if dtype is None:
            continue
        to_st[dtype] = st_name
        from_st[st_name] = (dtype, itemsize)
    return to_st, from_st


_TORCH_TO_ST, _ST_TO_TORCH = _build_dtype_tables()


def _storage_key(tensor: torch.Tensor) -> tuple[Any, int, int] | None:
    if tensor.device.type == "meta":
        return None
    try:
        storage = tensor.untyped_storage()
        ptr = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
    except Exception:
        ptr = int(tensor.data_ptr())
        nbytes = int(tensor.numel() * tensor.element_size())
    if ptr == 0 or nbytes == 0:
        return None
    return (str(tensor.device), ptr, nbytes)


def _check_shared_storage(tensors: Mapping[str, torch.Tensor]) -> None:
    seen: dict[tuple[Any, int, int], str] = {}
    for name, tensor in tensors.items():
        key = _storage_key(tensor)
        if key is None:
            continue
        if key in seen:
            raise RuntimeError(
                "Some tensors share the same underlying storage "
                f"({seen[key]!r} and {name!r}); safetensors does not support shared storage. "
                "Use safetensors.torch.save_model or clone one of the tensors first."
            )
        seen[key] = name


def _dtype_name(dtype: torch.dtype) -> str:
    name = _TORCH_TO_ST.get(dtype)
    if name is None:
        raise ValueError(f"Unsupported dtype for safetensors: {dtype}")
    return name


def save_file(
    tensors: Mapping[str, torch.Tensor],
    filename: os.PathLike[str] | str,
    metadata: Mapping[str, str] | None = None,
    *,
    config: EngineConfig | None = None,
) -> None:
    """Save a mapping of tensors in safetensors format using torch-3fs."""
    if not isinstance(tensors, Mapping):
        raise TypeError("tensors must be a mapping of name -> torch.Tensor")
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping of str -> str")
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("metadata keys and values must be strings")

    for name, tensor in tensors.items():
        if not isinstance(name, str):
            raise TypeError(f"tensor name must be str, got {type(name)!r}")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"value for {name!r} must be a torch.Tensor")
        if tensor.device.type == "meta":
            raise ValueError(f"Cannot save meta tensor {name!r}")

    _check_shared_storage(tensors)

    # Stage GPU / non-contiguous tensors to contiguous CPU views; keep them
    # alive until the synchronous write_ranges_from_buffers call returns.
    staged: dict[str, torch.Tensor] = {}
    keep_alive: list[torch.Tensor] = []
    for name, tensor in tensors.items():
        dtype_name = _dtype_name(tensor.dtype)
        del dtype_name
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            view = tensor.detach().to("cpu").contiguous()
            keep_alive.append(view)
        else:
            view = tensor
        if not view.is_contiguous():
            view = view.contiguous()
            keep_alive.append(view)
        staged[name] = view

    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)

    entries: dict[str, dict[str, Any]] = {}
    layouts: list[tuple[str, torch.Tensor, int, int]] = []
    offset = 0
    for name in sorted(staged):
        tensor = staged[name]
        dtype_name = _dtype_name(tensor.dtype)
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        entries[name] = {
            "dtype": dtype_name,
            "shape": [int(dim) for dim in tensor.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        layouts.append((name, tensor, offset, nbytes))
        offset += nbytes
    header.update(entries)

    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_json)) % 8
    header_bytes = header_json + b" " * pad
    prefix = struct.pack("<Q", len(header_bytes))
    prefix_and_header = prefix + header_bytes
    data_start = len(prefix_and_header)

    items: list[tuple[int, Any, int, int]] = [
        (0, prefix_and_header, 0, len(prefix_and_header))
    ]
    for _name, tensor, rel_offset, nbytes in layouts:
        if nbytes > 0:
            items.append((data_start + rel_offset, tensor, 0, nbytes))

    _torch_3fs.write_ranges_from_buffers(os.fspath(filename), items, config)
    del keep_alive


def _parse_header(
    filename: os.PathLike[str] | str,
) -> tuple[int, dict[str, tuple[torch.dtype, list[int], int, int]]]:
    path = os.fspath(filename)
    file_size = os.path.getsize(path)
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > _MAX_HEADER_BYTES:
            raise ValueError(
                f"safetensors header too large ({header_len} bytes > {_MAX_HEADER_BYTES})"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"safetensors header length {header_len} exceeds file size {file_size}"
            )
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated safetensors header")
    try:
        header = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    data_start = 8 + int(header_len)
    data_len = file_size - data_start
    parsed: dict[str, tuple[torch.dtype, list[int], int, int]] = {}
    spans: list[tuple[int, int, str]] = []

    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict):
                raise ValueError("__metadata__ must be a JSON object")
            continue
        if not isinstance(name, str) or not isinstance(info, dict):
            raise ValueError("invalid safetensors tensor entry")
        dtype_name = info.get("dtype")
        if not isinstance(dtype_name, str):
            raise ValueError(f"missing or invalid dtype for tensor {name!r}")
        if dtype_name not in _ST_TO_TORCH:
            raise ValueError(
                f"Unsupported safetensors dtype {dtype_name!r} for tensor {name!r}"
            )
        dtype, itemsize = _ST_TO_TORCH[dtype_name]
        shape = info.get("shape")
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape
        ):
            raise ValueError(f"invalid shape for tensor {name!r}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) for v in offsets)
        ):
            raise ValueError(f"invalid data_offsets for tensor {name!r}")
        start, end = offsets
        if start < 0 or end < start:
            raise ValueError(f"invalid data_offsets for tensor {name!r}")
        numel = 1
        for dim in shape:
            numel *= dim
        expected = numel * itemsize
        if end - start != expected:
            raise ValueError(
                f"tensor {name!r} byte size mismatch: offsets span {end - start}, "
                f"expected {expected}"
            )
        if end > data_len:
            raise ValueError(
                f"tensor {name!r} range [{start}, {end}) exceeds data region ({data_len})"
            )
        parsed[name] = (dtype, shape, start, end)
        spans.append((start, end, name))

    # Validate compact, non-overlapping coverage of the whole data region.
    spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise ValueError(
                f"tensor {name!r} is not contiguous with previous data (start={start}, expected={cursor})"
            )
        cursor = end
    if cursor != data_len:
        raise ValueError(
            f"tensor data does not cover the full data region ({cursor} != {data_len})"
        )
    return data_start, parsed


def _resolve_pin_memory(pin_memory: bool | None, device: Any) -> bool:
    if pin_memory is None:
        return str(torch.device(device)).startswith("cuda") and torch.cuda.is_available()
    if pin_memory is False:
        return False
    if pin_memory is True:
        if torch.cuda.is_available():
            return True
        warnings.warn(
            "pin_memory=True requested but CUDA is unavailable; falling back to pin_memory=False",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    raise TypeError("pin_memory must be True, False, or None")


def load_file(
    filename: os.PathLike[str] | str,
    device: Any = "cpu",
    *,
    pin_memory: bool | None = None,
    config: EngineConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Load a safetensors file directly into CPU (optionally pinned) tensors."""
    data_start, parsed = _parse_header(filename)
    effective_pin = _resolve_pin_memory(pin_memory, device)

    tensors: dict[str, torch.Tensor] = {}
    items: list[tuple[int, torch.Tensor, int, int]] = []
    for name, (dtype, shape, start, end) in parsed.items():
        tensor = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=effective_pin)
        tensors[name] = tensor
        nbytes = end - start
        if nbytes > 0:
            items.append((data_start + start, tensor, 0, nbytes))

    if items:
        _torch_3fs.read_ranges_into_buffers(os.fspath(filename), items, config)

    target = torch.device(device)
    if target.type != "cpu":
        tensors = {
            name: tensor.to(target, non_blocking=effective_pin)
            for name, tensor in tensors.items()
        }
    return tensors


class _SafetensorsPatch:
    """Handle returned by :func:`patch_safetensors`.

    Installs ``torch_3fs.safetensors.save_file`` / ``load_file`` on
    ``safetensors.torch`` (plus existing function-pointer aliases in imported
    ``transformers*`` / ``accelerate*`` / ``peft*`` modules) and restores them
    on :meth:`unpatch` or at the end of a ``with`` block.
    """

    def __init__(
        self,
        *,
        config: EngineConfig | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        import safetensors.torch as _st

        self._st = _st
        self._config = config
        self._pin_memory = pin_memory
        self._orig_save = _st.save_file
        self._orig_load = _st.load_file
        self._aliases: list[tuple[Any, str, Any, Any]] = []
        self._active = False

        def patched_save_file(tensors, filename, metadata=None):
            return save_file(tensors, filename, metadata, config=self._config)

        def patched_load_file(filename, device="cpu", **kwargs):
            return load_file(
                filename,
                device,
                pin_memory=self._pin_memory,
                config=self._config,
            )

        patched_save_file.__name__ = "save_file"
        patched_load_file.__name__ = "load_file"
        patched_save_file.__doc__ = (
            "safetensors.torch.save_file patched by torch_3fs.safetensors.patch_safetensors"
        )
        patched_load_file.__doc__ = (
            "safetensors.torch.load_file patched by torch_3fs.safetensors.patch_safetensors"
        )
        self._patched_save = patched_save_file
        self._patched_load = patched_load_file

        old_pairs = (
            (self._orig_save, patched_save_file),
            (self._orig_load, patched_load_file),
        )
        # Rebind function-pointer aliases in already-imported HF/Accelerate/PEFT
        # modules by inspecting mod.__dict__ directly (never triggering
        # transformers' _LazyModule.__getattr__).
        for mod_name, mod in list(sys.modules.items()):
            if not isinstance(mod_name, str) or not mod_name.startswith(
                ("transformers", "accelerate", "peft")
            ):
                continue
            if mod is None:
                continue
            try:
                mod_dict = mod.__dict__
            except Exception:
                continue
            if not isinstance(mod_dict, dict):
                continue
            for attr, value in list(mod_dict.items()):
                for old_fn, new_fn in old_pairs:
                    if value is old_fn:
                        mod_dict[attr] = new_fn
                        self._aliases.append((mod, attr, old_fn, new_fn))
                        break

        self._st.save_file = patched_save_file
        self._st.load_file = patched_load_file
        self._active = True

    def unpatch(self) -> None:
        """Restore the original ``safetensors.torch`` functions and aliases."""
        if not self._active:
            return
        self._active = False
        st_dict = self._st.__dict__
        if st_dict.get("save_file") is self._patched_save:
            self._st.save_file = self._orig_save
        if st_dict.get("load_file") is self._patched_load:
            self._st.load_file = self._orig_load
        for mod, attr, old_fn, new_fn in reversed(self._aliases):
            try:
                mod_dict = mod.__dict__
            except Exception:
                continue
            if isinstance(mod_dict, dict) and mod_dict.get(attr) is new_fn:
                mod_dict[attr] = old_fn
        self._aliases.clear()

    def __enter__(self) -> "_SafetensorsPatch":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.unpatch()
        return False


def patch_safetensors(
    *,
    config: EngineConfig | None = None,
    pin_memory: bool | None = None,
) -> _SafetensorsPatch:
    """Monkey-patch ``safetensors.torch.save_file`` / ``load_file`` to use torch-3fs.

    Intercepts ``safetensors.torch.save_file``, ``safetensors.torch.save_model``
    and ``safetensors.torch.load_file`` (lazy ``safe_open`` slicing is not
    intercepted). Can be used inline or as a context manager::

        patch = patch_safetensors()
        ...
        patch.unpatch()

        with patch_safetensors(config=cfg):
            ...
    """
    return _SafetensorsPatch(config=config, pin_memory=pin_memory)


__all__ = ["load_file", "patch_safetensors", "save_file"]
