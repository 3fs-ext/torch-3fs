# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import struct
import warnings

import pytest
import safetensors
import safetensors.torch as official_st
import torch

import torch_3fs.safetensors as t3st


def _make_dtype_tensors():
    torch.manual_seed(1234)
    specs = [
        ("BOOL", torch.bool),
        ("U8", torch.uint8),
        ("I8", torch.int8),
        ("I16", torch.int16),
        ("U16", torch.uint16),
        ("F16", torch.float16),
        ("BF16", torch.bfloat16),
        ("I32", torch.int32),
        ("U32", torch.uint32),
        ("F32", torch.float32),
        ("F64", torch.float64),
        ("I64", torch.int64),
        ("U64", torch.uint64),
        ("F8_E4M3", torch.float8_e4m3fn),
        ("F8_E5M2", torch.float8_e5m2),
    ]
    out = {}
    for name, dtype in specs:
        if dtype == torch.bool:
            t = torch.tensor([[True, False, True], [False, False, True]])
        elif dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            t = torch.randn(3, 4).to(dtype)
        elif dtype.is_floating_point:
            t = torch.randn(3, 4).to(dtype)
        else:
            t = torch.arange(12, dtype=torch.int32).reshape(3, 4).to(dtype)
        out[name] = t
    return out


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.shape == b.shape, (a.shape, b.shape)
    if a.dtype in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.bool,
    ):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    return torch.equal(a, b)


def test_save_file_all_dtypes_header_padding_and_metadata(tmp_path):
    tensors = _make_dtype_tensors()
    path = tmp_path / "all.safetensors"
    metadata = {"format": "pt", "author": "torch-3fs"}
    t3st.save_file(tensors, path, metadata=metadata)

    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    assert header_len % 8 == 0
    header_bytes = raw[8 : 8 + header_len]
    header = json.loads(header_bytes.decode("utf-8"))
    assert header["__metadata__"] == metadata
    assert "__metadata__" not in t3st.load_file(path)
    # Padding must be ASCII spaces (0x20), never NUL bytes.
    stripped = header_bytes.rstrip(b" ")
    assert b"\x00" not in header_bytes
    assert set(header_bytes[len(stripped) :]) <= {0x20}

    # Official safetensors reads torch-3fs output bit-exactly.
    official = official_st.load_file(path)
    assert set(official) == set(tensors)
    for name, expected in tensors.items():
        assert _bit_equal(official[name], expected), name
    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        assert f.metadata() == metadata

    # torch-3fs reads its own output bit-exactly.
    loaded = t3st.load_file(path)
    for name, expected in tensors.items():
        assert _bit_equal(loaded[name], expected), name


def test_official_safetensors_to_torch_3fs_bidirectional(tmp_path):
    tensors = _make_dtype_tensors()
    path = tmp_path / "official.safetensors"
    metadata = {"source": "official"}
    official_st.save_file(tensors, path, metadata=metadata)
    loaded = t3st.load_file(path)
    assert set(loaded) == set(tensors)
    for name, expected in tensors.items():
        assert _bit_equal(loaded[name], expected), name


def test_shared_storage_including_disjoint_views_rejected(tmp_path):
    base = torch.arange(100, dtype=torch.float32)
    # Disjoint byte ranges but same underlying storage: must be rejected.
    with pytest.raises(RuntimeError, match="safetensors.torch.save_model"):
        t3st.save_file({"left": base[:50], "right": base[50:]}, tmp_path / "shared1.safetensors")
    # Overlapping views also rejected.
    with pytest.raises(RuntimeError, match="share"):
        t3st.save_file({"all": base, "view": base[:10]}, tmp_path / "shared2.safetensors")
    # Two names for the exact same tensor rejected.
    same = torch.ones(4)
    with pytest.raises(RuntimeError, match="share"):
        t3st.save_file({"a": same, "b": same}, tmp_path / "shared3.safetensors")
    # Independent clones are accepted.
    out = tmp_path / "cloned.safetensors"
    t3st.save_file({"a": base[:50].clone(), "b": base[50:].clone()}, out)
    loaded = t3st.load_file(out)
    assert _bit_equal(loaded["a"], base[:50])
    assert _bit_equal(loaded["b"], base[50:])


def test_non_contiguous_and_gpu_staging_write_consistency(tmp_path):
    base = torch.arange(60, dtype=torch.float32).reshape(5, 12)
    non_contig = base[:, ::2]
    assert not non_contig.is_contiguous()
    path = tmp_path / "noncontig.safetensors"
    t3st.save_file({"nc": non_contig}, path)
    official = official_st.load_file(path)
    assert _bit_equal(official["nc"], non_contig.contiguous())
    mine = t3st.load_file(path)
    assert _bit_equal(mine["nc"], non_contig.contiguous())

    if torch.cuda.is_available():  # pragma: no cover - CPU CI host
        gpu = torch.randn(16, 8, device="cuda")
        gpu_path = tmp_path / "gpu.safetensors"
        t3st.save_file({"gpu": gpu}, gpu_path)
        assert _bit_equal(official_st.load_file(gpu_path)["gpu"], gpu.cpu())
        back = t3st.load_file(gpu_path, device="cuda")
        assert back["gpu"].device.type == "cuda"
        assert _bit_equal(back["gpu"].cpu(), gpu.cpu())


def test_pin_memory_tristate(tmp_path):
    path = tmp_path / "pin.safetensors"
    source = {"x": torch.arange(8, dtype=torch.float32)}
    t3st.save_file(source, path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_default = t3st.load_file(path, device="cpu", pin_memory=None)
        assert not caught
        assert _bit_equal(out_default["x"], source["x"])
        assert not out_default["x"].is_pinned()

    out_false = t3st.load_file(path, device="cpu", pin_memory=False)
    assert not out_false["x"].is_pinned()

    cuda = torch.cuda.is_available()
    if not cuda:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_true = t3st.load_file(path, device="cpu", pin_memory=True)
            assert len(caught) == 1
            assert "pin_memory=True" in str(caught[0].message)
            assert not out_true["x"].is_pinned()
            assert _bit_equal(out_true["x"], source["x"])
    else:  # pragma: no cover - CPU CI host
        out_true = t3st.load_file(path, device="cpu", pin_memory=True)
        assert out_true["x"].is_pinned()


def test_load_file_validation_and_unsupported_dtype(tmp_path):
    # Unknown dtype in header raises a clear ValueError.
    header = {
        "x": {"dtype": "NOPE", "shape": [1], "data_offsets": [0, 4]},
    }
    raw = json.dumps(header).encode()
    raw += b" " * ((-len(raw)) % 8)
    path = tmp_path / "bad_dtype.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 4)
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        t3st.load_file(path)

    # Oversized header length rejected before reading.
    big = tmp_path / "big_header.safetensors"
    big.write_bytes(struct.pack("<Q", 100 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="header too large"):
        t3st.load_file(big)

    # Unsupported torch dtype on save raises ValueError.
    with pytest.raises(ValueError, match="Unsupported dtype"):
        t3st.save_file({"c": torch.zeros(2, dtype=torch.complex64)}, tmp_path / "c.safetensors")


def test_safetensors_config_keyword(tmp_path):
    import torch_3fs

    cfg = torch_3fs.EngineConfig(num_workers=2, stream_buffer_bytes=1024 * 1024)
    path = tmp_path / "cfg.safetensors"
    tensors = {"a": torch.arange(64, dtype=torch.float32), "b": torch.randn(8, 8)}
    t3st.save_file(tensors, path, config=cfg)
    loaded = t3st.load_file(path, config=cfg)
    for key, value in tensors.items():
        assert _bit_equal(loaded[key], value)
