# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemBase

import torch_3fs
from torch_3fs import dcp as t3dcp


def test_pytorch_dcp_filesystem_hook_canary(tmp_path, monkeypatch):
    # Static assertion: all FileSystemBase abstract methods are implemented.
    abstract = set(getattr(FileSystemBase, "__abstractmethods__", set()))
    assert {
        "create_stream",
        "concat_path",
        "rename",
        "init_path",
        "mkdir",
        "exists",
        "rm_file",
        "validate_checkpoint_id",
    } <= abstract
    for name in abstract:
        assert hasattr(t3dcp.ThreeFsFileSystem, name), f"missing {name}"
    # Must be instantiable (no leftover abstract methods).
    t3dcp.ThreeFsFileSystem()

    calls = {"write": 0, "read": 0}
    orig_writer = t3dcp.ThreeFsBufferedWriter
    orig_reader = t3dcp.ThreeFsBufferedReader

    class CountingWriter(orig_writer):
        def __init__(self, *args, **kwargs):
            calls["write"] += 1
            super().__init__(*args, **kwargs)

    class CountingReader(orig_reader):
        def __init__(self, *args, **kwargs):
            calls["read"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(t3dcp, "ThreeFsBufferedWriter", CountingWriter)
    monkeypatch.setattr(t3dcp, "ThreeFsBufferedReader", CountingReader)

    state = {"a": torch.arange(64, dtype=torch.float32).reshape(8, 8)}
    ckpt = tmp_path / "canary"
    writer = t3dcp.ThreeFsFileSystemWriter(ckpt, config=torch_3fs.EngineConfig())
    dcp.save(state_dict=state, storage_writer=writer, checkpoint_id=ckpt, no_dist=True)
    assert calls["write"] > 0, "dcp.save did not use ThreeFsBufferedWriter"
    before_async = calls["write"]
    fut = dcp.async_save(
        state_dict=state,
        storage_writer=t3dcp.ThreeFsFileSystemWriter(
            tmp_path / "canary_async", config=torch_3fs.EngineConfig()
        ),
        checkpoint_id=tmp_path / "canary_async",
        no_dist=True,
    )
    fut.result()
    assert calls["write"] > before_async, "dcp.async_save did not use ThreeFsBufferedWriter"

    loaded = {"a": torch.zeros_like(state["a"])}
    reader = t3dcp.ThreeFsFileSystemReader(ckpt, config=torch_3fs.EngineConfig())
    dcp.load(state_dict=loaded, storage_reader=reader, checkpoint_id=ckpt, no_dist=True)
    assert calls["read"] > 0, "dcp.load did not use ThreeFsBufferedReader"
    assert torch.equal(loaded["a"], state["a"])


def test_sync_files_true_rejected(tmp_path):
    with pytest.raises(ValueError, match="sync_files=True is not supported"):
        t3dcp.ThreeFsFileSystemWriter(tmp_path / "bad", sync_files=True)


def test_dcp_save_load_roundtrip_and_reader_writer_config(tmp_path):
    ckpt = tmp_path / "ckpt"
    state = {
        "weight": torch.randn(32, 16),
        "bias": torch.randn(16),
        "step": torch.tensor(42, dtype=torch.int64),
        "empty": torch.empty(0, dtype=torch.float32),
    }
    cfg = torch_3fs.EngineConfig(num_workers=2, stream_buffer_bytes=1024 * 1024)
    writer = t3dcp.ThreeFsFileSystemWriter(
        ckpt,
        single_file_per_rank=True,
        thread_count=2,
        config=cfg,
    )
    assert isinstance(writer.fs, t3dcp.ThreeFsFileSystem)
    assert writer.sync_files is False
    dcp.save(state_dict=state, storage_writer=writer, checkpoint_id=ckpt, no_dist=True)

    assert (ckpt / ".metadata").exists()
    out = {
        "weight": torch.empty_like(state["weight"]),
        "bias": torch.empty_like(state["bias"]),
        "step": torch.empty_like(state["step"]),
        "empty": torch.empty_like(state["empty"]),
    }
    reader = t3dcp.ThreeFsFileSystemReader(ckpt, config=cfg)
    assert isinstance(reader.fs, t3dcp.ThreeFsFileSystem)
    dcp.load(state_dict=out, storage_reader=reader, checkpoint_id=ckpt, no_dist=True)
    for key, expected in state.items():
        assert torch.equal(out[key], expected), key


def test_filesystem_base_method_coverage(tmp_path):
    fs = t3dcp.ThreeFsFileSystem()
    root = fs.init_path(tmp_path / "fsroot")
    assert Path(root) == tmp_path / "fsroot"
    fs.mkdir(root)
    assert fs.exists(root)
    target = fs.concat_path(root, "data.bin")
    assert Path(target) == tmp_path / "fsroot" / "data.bin"

    with fs.create_stream(target, "wb") as stream:
        stream.write(b"payload")
    assert fs.exists(target)
    assert str(target) in fs.ls(root)

    renamed = fs.concat_path(root, "renamed.bin")
    fs.rename(target, renamed)
    assert not fs.exists(target)
    assert fs.exists(renamed)
    with fs.create_stream(renamed, "rb") as stream:
        assert stream.read() == b"payload"
    fs.rm_file(renamed)
    assert not fs.exists(renamed)

    with pytest.raises(ValueError, match="only supports 'rb' and 'wb'"):
        with fs.create_stream(target, "ab"):
            pass

    assert fs.validate_checkpoint_id(tmp_path) is True
    assert fs.validate_checkpoint_id("threefs://bucket/path") is False
