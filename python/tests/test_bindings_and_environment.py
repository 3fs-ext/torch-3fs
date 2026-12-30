# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import struct

import pytest
import torch

import torch_3fs
from torch_3fs import _torch_3fs


def test_probe_environment_and_config(tmp_path):
    probe = torch_3fs.probe_environment()
    for key in (
        "lib_loaded",
        "lib_error",
        "abi_generation",
        "path_on_3fs",
        "mount_point",
        "shm_avail_bytes",
        "rlimit_nofile",
        "default_config",
        "effective_config",
        "effective_config_error",
        "core_version",
    ):
        assert key in probe
    default = probe["default_config"]
    assert probe["effective_config"] is not None
    assert probe["effective_config"]["num_workers"] == 4
    assert probe["effective_config_error"] is None
    assert default["num_workers"] == 4
    assert default["iov_bytes"] == 32 * 1024 * 1024
    assert len(default) == 13

    cfg = torch_3fs.EngineConfig(num_workers=2, iov_bytes=8 * 1024 * 1024)
    assert cfg.num_workers == 2
    assert cfg.iov_bytes == 8 * 1024 * 1024
    cfg.num_workers = 3
    assert cfg.num_workers == 3
    with pytest.raises(ValueError):
        torch_3fs.EngineConfig(num_workers=0)
    with pytest.raises(ValueError):
        torch_3fs.EngineConfig(iov_bytes=12345)
    bad = torch_3fs.EngineConfig()
    bad.num_workers = 0
    with pytest.raises(ValueError):
        torch_3fs.open(tmp_path / "never.bin", "wb", config=bad)
    assert not (tmp_path / "never.bin").exists()


def test_range_apis_buffers_and_tensors_validation(tmp_path):
    path = tmp_path / "ranges.bin"
    header = b"01234567"
    data = torch.arange(16, dtype=torch.int32)
    byte_buf = bytearray(b"abcdefgh")
    items = [
        (0, header, 0, len(header)),
        (len(header), byte_buf, 2, 4),  # writes b"cdef"
        (len(header) + 4, data, 4, 32),  # int32 elements [1..8]
    ]
    _torch_3fs.write_ranges_from_buffers(os.fspath(path), items)

    assert path.read_bytes()[:8] == header
    assert path.read_bytes()[8:12] == b"cdef"
    expected_tail = data[1:9].numpy().tobytes()
    assert path.read_bytes()[12:] == expected_tail

    out_header = bytearray(8)
    out_buf = bytearray(4)
    out_data = torch.zeros(8, dtype=torch.int32)
    read_items = [
        (0, out_header, 0, 8),
        (8, out_buf, 0, 4),
        (12, out_data, 0, 32),
    ]
    _torch_3fs.read_ranges_into_buffers(os.fspath(path), read_items)
    assert bytes(out_header) == header
    assert bytes(out_buf) == b"cdef"
    assert torch.equal(out_data, data[1:9])

    # Overlapping file ranges are rejected before any I/O.
    buf = bytearray(16)
    with pytest.raises(ValueError, match="overlapping file ranges"):
        _torch_3fs.write_ranges_from_buffers(
            os.fspath(tmp_path / "overlap.bin"),
            [(0, buf, 0, 8), (4, buf, 0, 8)],
        )

    # requires_grad=True destination tensors are rejected.
    grad_target = torch.zeros(8, dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="require gradients"):
        _torch_3fs.read_ranges_into_buffers(
            os.fspath(path), [(12, grad_target, 0, 32)]
        )

    # Inference tensors are rejected as destinations.
    with torch.inference_mode():
        infer_target = torch.zeros(8, dtype=torch.float32)
    with pytest.raises(ValueError, match="inference"):
        _torch_3fs.read_ranges_into_buffers(
            os.fspath(path), [(12, infer_target, 0, 32)]
        )

    # Read-only bytes destination is rejected.
    with pytest.raises(ValueError, match="writable"):
        _torch_3fs.read_ranges_into_buffers(
            os.fspath(path), [(0, b"readonly", 0, 8)]
        )

    # Non-CPU / non-contiguous tensor sources are rejected.
    non_contig = torch.arange(16, dtype=torch.int32).reshape(4, 4)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        _torch_3fs.write_ranges_from_buffers(
            os.fspath(tmp_path / "nc.bin"), [(0, non_contig, 0, non_contig.numel() * 4)]
        )

    # Out-of-range byte_offset + nbytes rejected.
    with pytest.raises(ValueError, match="exceeds"):
        _torch_3fs.write_ranges_from_buffers(
            os.fspath(tmp_path / "oob.bin"), [(0, header, 0, len(header) + 1)]
        )


def test_safetensors_written_with_range_api_is_parseable(tmp_path):
    # Ensure torch_3fs.safetensors and the low-level range API agree.
    import torch_3fs.safetensors as t3st

    path = tmp_path / "x.safetensors"
    t = torch.arange(12, dtype=torch.float32)
    t3st.save_file({"t": t}, path)
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + hlen].decode())
    assert header["t"]["dtype"] == "F32"
    assert header["t"]["data_offsets"] == [0, 48]


def test_environment_config_applies_when_config_none(tmp_path, monkeypatch):
    import torch_3fs.safetensors as t3st

    monkeypatch.setenv("TORCH_3FS_WORKERS", "2")
    monkeypatch.setenv("TORCH_3FS_STREAM_BUF", "1MiB")
    probe = torch_3fs.probe_environment()
    assert probe["effective_config"]["num_workers"] == 2
    assert probe["effective_config"]["stream_buffer_bytes"] == 1024 * 1024
    env_cfg = torch_3fs.EngineConfig.from_env()
    assert env_cfg.num_workers == 2
    assert env_cfg.stream_buffer_bytes == 1024 * 1024

    stream_file = tmp_path / "env-stream.bin"
    with torch_3fs.open(stream_file, "wb") as w:
        w.write(b"stream-buffer-env")
    with torch_3fs.open(stream_file, "rb") as r:
        assert r._window == 1024 * 1024
        assert r.read() == b"stream-buffer-env"

    # config=None must honor TORCH_3FS_FALLBACK_POSIX=0 for all entry points.
    monkeypatch.setenv("TORCH_3FS_FALLBACK_POSIX", "0")
    path = tmp_path / "no-fallback.bin"
    with pytest.raises(OSError):
        torch_3fs.open(path, "wb")
    assert not path.exists()
    with pytest.raises(OSError):
        _torch_3fs.write_ranges_from_buffers(os.fspath(path), [(0, b"data", 0, 4)], None)
    with pytest.raises(OSError):
        t3st.save_file({"x": torch.zeros(4)}, tmp_path / "no-fallback.safetensors")

    # Invalid env config is surfaced in probe_environment without crashing.
    monkeypatch.setenv("TORCH_3FS_WORKERS", "not-a-number")
    probe_bad = torch_3fs.probe_environment()
    assert probe_bad["effective_config"] is None
    assert probe_bad["effective_config_error"] is not None
    with pytest.raises(ValueError):
        torch_3fs.open(path, "wb")
    with pytest.raises(ValueError):
        torch_3fs.EngineConfig.from_env()


def test_probe_environment_lib_path_env_fallback(monkeypatch):
    monkeypatch.delenv("TORCH_3FS_LIB_PATH", raising=False)
    monkeypatch.delenv("LANCE_3FS_LIB_PATH", raising=False)
    fake = "/definitely/not/libhf3fs_api_shared.so"
    monkeypatch.setenv("TORCH_3FS_LIB_PATH", fake)
    probe = torch_3fs.probe_environment()
    assert probe["lib_loaded"] is False
    assert probe["lib_error"] is not None
    assert "libhf3fs_api_shared.so" in probe["lib_error"]


def test_prepare_items_strict_tensor_and_conj_checks(tmp_path):
    path = tmp_path / "strict.bin"

    class FakeTensor:
        def data_ptr(self):
            return 1

    with pytest.raises(TypeError):
        _torch_3fs.write_ranges_from_buffers(os.fspath(path), [(0, FakeTensor(), 0, 4)])

    complex_tensor = torch.tensor([1 + 2j, 3 + 4j])
    conj_view = torch.conj(complex_tensor)
    assert conj_view.is_conj()
    with pytest.raises(ValueError, match="conjugated"):
        _torch_3fs.write_ranges_from_buffers(
            os.fspath(path), [(0, conj_view, 0, conj_view.numel() * 8)]
        )
    if hasattr(torch, "_neg_view"):
        neg_view = torch._neg_view(torch.tensor([1.0, 2.0]))
        with pytest.raises(ValueError, match="negated"):
            _torch_3fs.write_ranges_from_buffers(
                os.fspath(path), [(0, neg_view, 0, neg_view.numel() * 4)]
            )
