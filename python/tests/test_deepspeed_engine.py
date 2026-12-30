# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import inspect
import os
import subprocess
import sys
import types

import pytest
import torch

import torch_3fs
from torch_3fs.deepspeed import ThreeFsCheckpointEngine


def test_deepspeed_protocol_roundtrip(tmp_path):
    import deepspeed  # noqa: F401
    from deepspeed.runtime.checkpoint_engine.checkpoint_engine import CheckpointEngine
    from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import (
        TorchCheckpointEngine,
    )

    assert issubclass(ThreeFsCheckpointEngine, CheckpointEngine)
    # makedirs signature default must match the aligned DeepSpeed base class.
    assert (
        inspect.signature(ThreeFsCheckpointEngine.makedirs).parameters["exist_ok"].default
        == inspect.signature(CheckpointEngine.makedirs).parameters["exist_ok"].default
    )

    engine = ThreeFsCheckpointEngine(
        config_params=None, engine_config=torch_3fs.EngineConfig()
    )
    assert engine.create("tag-1") is None
    # DeepSpeed 0.20+ passes a checkpoint info object with a `.tag` attribute.
    info = types.SimpleNamespace(tag="tag-info")
    assert engine.create(info) is None

    engine.makedirs(tmp_path / "nested" / "dir", exist_ok=True)
    assert (tmp_path / "nested" / "dir").is_dir()

    path = os.fspath(tmp_path / "nested" / "dir" / "model.pt")
    state = {
        "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "namespace": argparse.Namespace(step=3, label="ckpt"),
    }
    engine.save(state, path)
    assert os.path.exists(path)
    assert os.listdir(os.fspath(tmp_path / "nested" / "dir")) == ["model.pt"]

    loaded = engine.load(path)
    assert torch.equal(loaded["weight"], state["weight"])
    assert loaded["namespace"] == state["namespace"]
    assert engine.commit("tag-1") is True
    assert engine.commit(info) is True

    # A TorchCheckpointEngine-style constructor also works.
    ref = TorchCheckpointEngine(config_params=None)
    assert hasattr(ref, "save") and hasattr(engine, "save")


def test_deepspeed_absent_fallback_object_base(tmp_path):
    script = f"""
import sys
sys.modules["deepspeed"] = None
import argparse, os, torch
from pathlib import Path
import torch_3fs.deepspeed as t3ds
assert t3ds._HAS_DEEPSPEED_BASE is False
assert t3ds.ThreeFsCheckpointEngine.__mro__[1] is object
eng = t3ds.ThreeFsCheckpointEngine()
assert eng.create("tag") is None
eng.makedirs(Path({os.fspath(tmp_path)!r}) / "d" / "e", exist_ok=True)
state = {{"x": torch.arange(5), "ns": argparse.Namespace(a=1)}}
p = os.path.join({os.fspath(tmp_path)!r}, "d", "e", "m.pt")
assert eng.save(state, p) is None
out = eng.load(p)
assert torch.equal(out["x"], state["x"])
assert out["ns"] == state["ns"]
assert eng.commit("tag") is True
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
