# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import inspect
import io
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any, Union

from torch.distributed.checkpoint.filesystem import (
    FileSystemBase,
    FileSystemReader,
    FileSystemWriter,
)

from .io_stream import ThreeFsBufferedReader, ThreeFsBufferedWriter

PathLike = Union[str, os.PathLike]


class ThreeFsFileSystem(FileSystemBase):
    """DCP FileSystemBase backed by torch-3fs streams (atomic write + USRBIO read)."""

    def __init__(self, config: Any = None) -> None:
        self.config = config

    @contextlib.contextmanager
    def create_stream(
        self, path: PathLike, mode: str
    ) -> Generator[io.IOBase, None, None]:
        if mode == "wb":
            with ThreeFsBufferedWriter(os.fspath(path), config=self.config) as stream:
                yield stream
        elif mode == "rb":
            with ThreeFsBufferedReader(os.fspath(path), config=self.config) as stream:
                yield stream
        else:
            raise ValueError(
                f"ThreeFsFileSystem.create_stream only supports 'rb' and 'wb' modes, got {mode!r}"
            )

    def concat_path(self, path: PathLike, suffix: str) -> PathLike:
        return Path(path) / suffix

    def init_path(self, path: PathLike) -> PathLike:
        return Path(path)

    def rename(self, path: PathLike, new_path: PathLike) -> None:
        os.replace(os.fspath(path), os.fspath(new_path))

    def mkdir(self, path: PathLike) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: PathLike) -> bool:
        if isinstance(checkpoint_id, Path):
            return True
        if "://" in str(checkpoint_id):
            return False
        path = Path(checkpoint_id)
        for candidate in [path, *path.parents]:
            if candidate.exists() and os.access(str(candidate), os.W_OK):
                return True
        return False

    def exists(self, path: PathLike) -> bool:
        return Path(path).exists()

    def rm_file(self, path: PathLike) -> None:
        Path(path).unlink()

    def ls(self, path: PathLike) -> list[str]:
        return [str(p) for p in Path(path).iterdir()]


def _filter_kwargs(
    fn: Any, kwargs: dict[str, Any]
) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    unknown = [k for k in kwargs if k not in params and not has_var_kw]
    if unknown:
        raise TypeError(
            f"{fn.__qualname__}() got unexpected keyword argument(s): {', '.join(unknown)}"
        )
    return {k: v for k, v in kwargs.items() if k in params or has_var_kw}


class ThreeFsFileSystemWriter(FileSystemWriter):
    """DCP StorageWriter writing through torch-3fs atomic USRBIO streams."""

    def __init__(
        self,
        path: PathLike,
        single_file_per_rank: bool = True,
        sync_files: bool = False,
        thread_count: int = 1,
        per_thread_copy_ahead: int = 10_000_000,
        cache_staged_state_dict: bool = False,
        overwrite: bool = True,
        _extensions: Any = None,
        serialization_format: Any = None,
        *,
        config: Any = None,
        **kwargs: Any,
    ) -> None:
        if sync_files:
            raise ValueError(
                "sync_files=True is not supported by torch_3fs: "
                "ThreeFsBufferedWriter.close() already performs fsync + atomic rename "
                "and its stream does not expose fileno(), so os.fsync(stream.fileno()) cannot work"
            )
        fs = ThreeFsFileSystem(config)
        parent_init = FileSystemWriter.__init__
        params = inspect.signature(parent_init).parameters
        call_kwargs: dict[str, Any] = {
            "single_file_per_rank": single_file_per_rank,
            "sync_files": False,
            "thread_count": thread_count,
            "per_thread_copy_ahead": per_thread_copy_ahead,
            "cache_staged_state_dict": cache_staged_state_dict,
            "overwrite": overwrite,
            "_extensions": _extensions,
        }
        if serialization_format is not None:
            call_kwargs["serialization_format"] = serialization_format
        if "_filesystem" in params:
            call_kwargs["_filesystem"] = fs
        elif "filesystem" in params:
            call_kwargs["filesystem"] = fs
        call_kwargs.update(kwargs)
        filtered = _filter_kwargs(parent_init, call_kwargs)
        super().__init__(path, **filtered)
        self.fs = fs
        self.engine_config = config
        if not hasattr(self, "fs"):
            raise RuntimeError("parent StorageWriter did not expose self.fs for stream dispatch")


class ThreeFsFileSystemReader(FileSystemReader):
    """DCP StorageReader reading through torch-3fs buffered USRBIO streams."""

    def __init__(
        self,
        path: PathLike,
        *,
        config: Any = None,
        **kwargs: Any,
    ) -> None:
        fs = ThreeFsFileSystem(config)
        parent_init = FileSystemReader.__init__
        filtered = _filter_kwargs(parent_init, kwargs)
        super().__init__(path, **filtered)
        self.fs = fs
        self.engine_config = config


__all__ = [
    "ThreeFsFileSystem",
    "ThreeFsFileSystemReader",
    "ThreeFsFileSystemWriter",
]
