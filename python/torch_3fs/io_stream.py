# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any, Optional

from . import _torch_3fs

logger = logging.getLogger(__name__)

_DEFAULT_STREAM_BUFFER = 16 * 1024 * 1024


def _window_size(config: Any) -> int:
    if config is not None:
        value = getattr(config, "stream_buffer_bytes", None)
        if value:
            return int(value)
    return _DEFAULT_STREAM_BUFFER


class ThreeFsBufferedWriter(io.BufferedIOBase):
    """Write-only buffered stream backed by ``torch-3fs`` AtomicFileWriter."""

    def __init__(self, path: os.PathLike[str] | str, config: Any = None) -> None:
        self.name = os.fspath(path)
        self.mode = "wb"
        self._closed = False
        self._raw: Any = _torch_3fs.BufferedWriter(self.name, config)

    @property
    def closed(self) -> bool:  # type: ignore[override]
        return self._closed or self._raw is None or bool(getattr(self._raw, "closed", False))

    def _check_open(self) -> Any:
        if self._closed or self._raw is None:
            raise ValueError("I/O operation on closed file.")
        return self._raw

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")

    def tell(self) -> int:
        return int(self._check_open().tell())

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        raw = self._check_open()
        if offset == 0 and whence == io.SEEK_CUR:
            return int(raw.tell())
        raise io.UnsupportedOperation(
            "ThreeFsBufferedWriter only supports seek(0, io.SEEK_CUR) position queries"
        )

    def write(self, b: Any) -> int:  # type: ignore[override]
        raw = self._check_open()
        if isinstance(b, str):
            raise TypeError("a bytes-like object is required, not 'str'")
        view = memoryview(b)
        if view.ndim != 1 or view.format not in ("B", "b", "c"):
            view = view.cast("B")
        return int(raw.write(view))

    def flush(self) -> None:
        raw = self._check_open()
        raw.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        raw, self._raw = self._raw, None
        if raw is not None:
            raw.close()

    def abort(self) -> None:
        """Discard buffered data and remove the temporary file."""
        raw, self._raw = self._raw, None
        self._closed = True
        if raw is not None:
            raw.abort()

    def __enter__(self) -> "ThreeFsBufferedWriter":
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is None:
            self.close()
        else:
            try:
                self.abort()
            except Exception as exc:  # pragma: no cover - defensive logging path
                logger.warning("torch_3fs writer abort failed during exception handling: %s", exc)
        return False


class ThreeFsBufferedReader(io.BufferedIOBase):
    """Seekable read-only buffered stream backed by ``torch-3fs`` BatchFileReader."""

    def __init__(self, path: os.PathLike[str] | str, config: Any = None) -> None:
        self.name = os.fspath(path)
        self.mode = "rb"
        self._closed = False
        self._lock = threading.RLock()
        self._raw: Any = _torch_3fs.BufferedReader(self.name, config)
        self._file_size = int(self._raw.file_size())
        raw_window = getattr(self._raw, "stream_buffer_bytes", None)
        self._window = max(
            1,
            int(raw_window) if raw_window is not None else _window_size(config),
        )
        self._pos = 0
        self._buf_start = 0
        self._buf = b""

    @property
    def closed(self) -> bool:  # type: ignore[override]
        return self._closed or self._raw is None

    def _check_open(self) -> Any:
        if self._closed or self._raw is None:
            raise ValueError("I/O operation on closed file.")
        return self._raw

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return True

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")

    def tell(self) -> int:
        with self._lock:
            self._check_open()
            return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        with self._lock:
            self._check_open()
            if whence == io.SEEK_SET:
                base = 0
            elif whence == io.SEEK_CUR:
                base = self._pos
            elif whence == io.SEEK_END:
                base = self._file_size
            else:
                raise ValueError(f"invalid whence ({whence}, should be 0, 1 or 2)")
            new_pos = base + int(offset)
            if new_pos < 0:
                raise OSError(22, "Invalid argument")
            if self._buf and self._buf_start <= new_pos < self._buf_start + len(self._buf):
                self._pos = new_pos
                return self._pos
            self._pos = new_pos
            self._buf = b""
            self._buf_start = new_pos
            return self._pos

    def _fill(self) -> None:
        raw = self._check_open()
        if self._pos >= self._file_size:
            self._buf = b""
            self._buf_start = self._pos
            return
        want = min(self._window, self._file_size - self._pos)
        self._buf = raw.read_at(self._pos, want)
        self._buf_start = self._pos

    def _available(self) -> int:
        if self._pos < self._buf_start:
            return 0
        end = self._buf_start + len(self._buf)
        if self._pos >= end:
            return 0
        return end - self._pos

    def _copy_out(self, target: memoryview, max_bytes: int) -> int:
        written = 0
        while written < max_bytes:
            avail = self._available()
            if avail == 0:
                if self._pos >= self._file_size:
                    break
                self._fill()
                avail = self._available()
                if avail == 0:
                    break
            take = min(max_bytes - written, avail)
            offset = self._pos - self._buf_start
            target[written : written + take] = self._buf[offset : offset + take]
            self._pos += take
            written += take
        if self._pos - self._buf_start >= len(self._buf):
            self._buf = b""
            self._buf_start = self._pos
        return written

    def read(self, size: int = -1) -> bytes:  # type: ignore[override]
        with self._lock:
            self._check_open()
            if size is None or size < 0:
                remaining = max(0, self._file_size - self._pos)
                out = bytearray()
                while remaining > 0:
                    chunk = self._read_chunks(min(self._window, remaining))
                    if not chunk:
                        break
                    out.extend(chunk)
                    remaining -= len(chunk)
                return bytes(out)
            if size == 0:
                return b""
            return self._read_chunks(size)

    def _read_chunks(self, size: int) -> bytes:
        if self._pos >= self._file_size:
            return b""
        limit = min(size, self._file_size - self._pos)
        out = bytearray(limit)
        view = memoryview(out)
        got = self._copy_out(view, limit)
        return bytes(out[:got])

    def readinto(self, b: Any) -> int:  # type: ignore[override]
        with self._lock:
            self._check_open()
            view = memoryview(b)
            if view.readonly:
                raise TypeError("readinto() argument must be read-write bytes-like object")
            if view.ndim != 1 or view.format not in ("B", "b", "c"):
                view = view.cast("B")
            if view.nbytes == 0:
                return 0
            return int(self._copy_out(view, view.nbytes))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            raw, self._raw = self._raw, None
            self._buf = b""
            if raw is not None:
                raw.close()

    def __enter__(self) -> "ThreeFsBufferedReader":
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False
