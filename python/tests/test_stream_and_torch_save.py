# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import os
import pathlib
import threading

import pytest
import torch

import torch_3fs


def _tmp_names(directory: pathlib.Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".t3fs.tmp.")]


def test_open_rejects_invalid_modes(tmp_path):
    path = tmp_path / "bad.bin"
    for mode in ("ab", "r+b", "w+b", "xb", "r", "w"):
        with pytest.raises(ValueError, match="only supports binary 'rb' and 'wb' modes"):
            torch_3fs.open(path, mode)
        assert not path.exists()


def test_flush_semantics_and_atomic_publish(tmp_path):
    path = tmp_path / "atomic.bin"
    writer = torch_3fs.open(path, "wb")
    assert writer.write(b"hello ") == 6
    assert writer.tell() == 6
    writer.flush()
    assert not path.exists(), "flush must not publish the final path"
    assert _tmp_names(tmp_path), "flush should have written the hidden tmp file"
    assert writer.write(b"world") == 5
    writer.flush()
    assert not path.exists()
    writer.close()
    assert path.read_bytes() == b"hello world"
    assert _tmp_names(tmp_path) == []
    # close is idempotent
    writer.close()
    assert writer.closed


def test_fileno_and_writer_seek_semantics(tmp_path):
    path = tmp_path / "seek.bin"
    with torch_3fs.open(path, "wb") as writer:
        writer.write(b"abcdef")
        assert writer.seekable() is False
        assert writer.seek(0, io.SEEK_CUR) == 6
        with pytest.raises(io.UnsupportedOperation):
            writer.seek(0, io.SEEK_SET)
        with pytest.raises(io.UnsupportedOperation):
            writer.seek(1, io.SEEK_CUR)
        with pytest.raises(io.UnsupportedOperation):
            writer.seek(0, io.SEEK_END)
        with pytest.raises(io.UnsupportedOperation):
            writer.fileno()
        with pytest.raises(io.UnsupportedOperation):
            writer.read(1)

    with torch_3fs.open(path, "rb") as reader:
        assert reader.seekable() is True
        assert reader.read(3) == b"abc"
        assert reader.tell() == 3
        assert reader.seek(0, io.SEEK_END) == 6
        assert reader.read(10) == b""
        assert reader.seek(-2, io.SEEK_END) == 4
        assert reader.read() == b"ef"
        assert reader.seek(1) == 1
        buf = bytearray(3)
        assert reader.readinto(buf) == 3
        assert buf == b"bcd"
        assert reader.tell() == 4
        assert reader.seek(100) == 100
        assert reader.read(10) == b""
        with pytest.raises(io.UnsupportedOperation):
            reader.fileno()
        with pytest.raises(io.UnsupportedOperation):
            reader.write(b"x")


def test_long_filename_250_chars(tmp_path):
    name = "f" * 250
    path = tmp_path / name
    writer = torch_3fs.open(path, "wb")
    writer.write(b"long-name-data")
    writer.flush()
    tmp_names = _tmp_names(tmp_path)
    assert tmp_names, "expected hidden tmp file while writer open"
    assert all(len(n.encode()) <= 240 for n in tmp_names)
    writer.close()
    assert path.exists()
    assert path.read_bytes() == b"long-name-data"
    assert _tmp_names(tmp_path) == []


def test_with_exception_does_not_override_or_leave_tmp(tmp_path):
    path = tmp_path / "existing.bin"
    path.write_bytes(b"original")

    with pytest.raises(RuntimeError, match="boom"):
        with torch_3fs.open(path, "wb") as writer:
            writer.write(b"partial data")
            writer.flush()
            raise RuntimeError("boom")

    assert path.read_bytes() == b"original"
    assert _tmp_names(tmp_path) == []


def test_torch_save_and_load_via_open(tmp_path):
    path = tmp_path / "model.pt"
    state = {
        "weight": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "meta": {"step": 7, "name": "checkpoint"},
        "list": [torch.ones(2), torch.zeros(3, dtype=torch.int64)],
    }
    with torch_3fs.open(path, "wb") as f:
        torch.save(state, f)

    assert path.exists()
    assert _tmp_names(tmp_path) == []
    with torch_3fs.open(path, "rb") as f:
        loaded = torch.load(f, weights_only=False)
    assert torch.equal(loaded["weight"], state["weight"])
    assert loaded["meta"] == state["meta"]
    assert torch.equal(loaded["list"][0], state["list"][0])
    assert torch.equal(loaded["list"][1], state["list"][1])
    assert not os.path.exists(str(path) + ".t3fs.tmp")


def test_reader_seek_within_prefetch_window(tmp_path):
    path = tmp_path / "window.bin"
    payload = bytes(range(256)) * 4
    with torch_3fs.open(path, "wb") as w:
        w.write(payload)
    with torch_3fs.open(path, "rb") as r:
        assert r.read(16) == payload[:16]
        assert r.tell() == 16
        assert r.seek(8) == 8
        assert r.read(8) == payload[8:16]
        assert r.seek(-4, io.SEEK_CUR) == 12
        assert r.read(4) == payload[12:16]
        assert r.seek(200) == 200
        assert r.read(10) == payload[200:210]


def test_concurrent_writer_polling_and_shared_reader(tmp_path):
    # Writer: background thread writes/flushes while main thread polls
    # tell()/closed. This guards against GIL <-> Mutex lock-order inversion.
    path = tmp_path / "concurrent-write.bin"
    cfg = torch_3fs.EngineConfig(num_workers=1, stream_buffer_bytes=1024 * 1024)
    writer = torch_3fs.open(path, "wb", config=cfg)
    chunk = bytes((i % 251) for i in range(512 * 1024))
    errors: list[BaseException] = []
    started = threading.Event()

    def writer_worker():
        try:
            started.set()
            for _ in range(32):
                writer.write(chunk)
                writer.flush()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    t = threading.Thread(target=writer_worker, daemon=True)
    t.start()
    assert started.wait(timeout=5)
    polls = 0
    while t.is_alive():
        writer.tell()
        writer.closed
        polls += 1
    t.join(timeout=15)
    assert not t.is_alive(), "writer concurrency deadlock"
    assert not errors, errors
    assert polls > 0
    writer.close()
    assert path.read_bytes() == chunk * 32

    # Reader: multiple threads share one ThreeFsBufferedReader and consume
    # distinct 1024-byte chunks; results must be complete and non-duplicated.
    chunks = [bytes([i]) * 1024 for i in range(64)]
    read_path = tmp_path / "concurrent-read.bin"
    with torch_3fs.open(read_path, "wb", config=cfg) as w:
        for c in chunks:
            w.write(c)
    reader = torch_3fs.open(read_path, "rb", config=cfg)
    results: list[bytes] = []
    results_lock = threading.Lock()
    read_errors: list[BaseException] = []

    def reader_worker():
        try:
            local = []
            while True:
                data = reader.read(1024)
                if not data:
                    break
                local.append(data)
                reader.tell()
            with results_lock:
                results.extend(local)
        except BaseException as exc:  # pragma: no cover - failure path
            read_errors.append(exc)

    threads = [threading.Thread(target=reader_worker, daemon=True) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15)
    assert all(not th.is_alive() for th in threads), "reader concurrency deadlock"
    assert not read_errors, read_errors
    assert sorted(results) == chunks
    reader.close()
