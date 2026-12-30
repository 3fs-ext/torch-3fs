# torch-3fs

`torch-3fs` is a lightweight, high-throughput storage plugin that brings DeepSeek 3FS
`USRBIO` to PyTorch checkpointing and model-weight I/O. It is the write-path sibling of
[`lance-3fs`](https://github.com/3fs-ext/lance-3fs): both projects share the same
zero-build-dependency `hf3fs-usrbio-sys` C ABI layer, with `torch-3fs` focused on
large sequential checkpoint writes and parallel model-weight reads.

## Highlights

- **Zero build-time C++/RDMA/PyTorch dependencies** — the Rust core (`torch-3fs-core`)
  is pure synchronous Rust; the Python extension is built with PyO3 `abi3-py311`.
- **3FS `main` and `vnext` ABI adaptive** — runtime `dlopen("libhf3fs_api_shared.so")`
  selects ABI-specific ring flags (`HF3FS_IOR_STRICT_BATCH`,
  `HF3FS_IOR_FORBID_READ_HOLES`, `HF3FS_REG_FD_NO_DUPFD`).
- **Precise POSIX fallback** — paths that are not on 3FS, hosts without the 3FS client
  library, and `/dev/shm` resource exhaustion (`ENOSPC`, `ENOMEM`, `EMFILE`, `ENFILE`)
  fall back to a symmetric multi-threaded `pread`/`pwrite` implementation when
  `fallback_posix=True`. Real I/O or daemon errors such as `EIO` are never hidden behind
  a silent fallback.
- **Strict 3FS write contract** — 4 MiB file-offset-aligned slicing, `userdata`-mapped
  CQE validation with out-of-order completion support, `fsync` (or optional
  `HF3FS_IOC_FSYNC` ioctl), `dereg_fd`, `close`, and atomic `rename` publishing.
- **Fork-safe by design** — process-owner guards reject inherited handles in forked
  children; child cleanup clears process-local registered-fd rows without touching
  parent threads, files, or shared memory. `multiprocessing_context="spawn"` is
  recommended for multi-process workloads.
- **Drop-in PyTorch adapters**:
  - `torch_3fs.open` — binary `"rb"`/`"wb"` file-like streams compatible with
    `torch.save` / `torch.load`
  - `torch_3fs.safetensors` — official-format `save_file` / `load_file` with direct
    range I/O into CPU (optionally pinned) tensors
  - `torch_3fs.dcp` — `torch.distributed.checkpoint` `FileSystemBase` integration
  - `torch_3fs.deepspeed` — `ThreeFsCheckpointEngine` compatible with DeepSpeed's
    `TorchCheckpointEngine` protocol (zero hard dependency on DeepSpeed)

## Repository Layout

```text
.
├── Cargo.toml                  # Workspace: torch-3fs-core, torch-3fs-py
├── pyproject.toml              # Maturin build configuration
├── crates/
│   ├── torch-3fs-core/         # Pure Rust synchronous engine (no PyO3 dependency)
│   │   ├── src/
│   │   │   ├── config.rs       # EngineConfig, environment parsing, /dev/shm budget
│   │   │   ├── error.rs        # Torch3fsError classification
│   │   │   ├── fork_guard.rs   # PidGuard and fork migration guidance
│   │   │   ├── mount.rs        # New-file-safe 3FS mount resolution
│   │   │   ├── engine.rs       # EngineRegistry, worker pool, USRBIO loops
│   │   │   ├── writer.rs       # AtomicFileWriter (five-step publish protocol)
│   │   │   ├── reader.rs       # BatchFileReader (parallel ranged reads)
│   │   │   └── posix_io.rs     # Multi-threaded POSIX fallback
│   │   └── tests/              # Core acceptance gates and real fork() test
│   └── torch-3fs-py/           # PyO3 bindings (_torch_3fs extension module)
├── python/
│   ├── torch_3fs/              # Python package and adapters
│   └── tests/                  # Pytest gates (stream, safetensors, DCP, DeepSpeed, fork/spawn)
├── requirements-dev.txt        # Pinned versions for local/CI Python gates
└── .github/workflows/ci.yml    # Rust + CPU Python CI
```

## Installation

### Prebuilt abi3 wheels

Download the matching `abi3` wheel (CPython 3.11+, Linux x86_64 / aarch64) from
[GitHub Releases](https://github.com/3fs-ext/torch-3fs/releases) and install it:

```bash
pip install torch_3fs-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl
```

Once PyPI publishing is enabled, `pip install torch-3fs` works as well. The wheel has
no declared runtime dependencies; install `torch` / `safetensors` separately for the
PyTorch adapters.

### Build from source

Requirements:

- Rust `1.98.0+` (the repository pins `1.98.1` in `rust-toolchain.toml`)
- Python `3.11+`
- No 3FS C++ headers or libraries are needed at build time

Build and install the development extension into a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1"
DS_BUILD_OPS=0 pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-dev.txt
maturin develop
```

On a host with a real 3FS mount, ensure `libhf3fs_api_shared.so` is discoverable via
`TORCH_3FS_LIB_PATH`, `LANCE_3FS_LIB_PATH`, or the system library search path.

## Usage

### Stream I/O and `torch.save` / `torch.load`

```python
import torch
import torch_3fs

with torch_3fs.open("/3fs/ckpt/model.pt", "wb") as f:
    torch.save({"weight": torch.randn(1024, 1024)}, f)

with torch_3fs.open("/3fs/ckpt/model.pt", "rb") as f:
    state = torch.load(f, weights_only=False)
```

Only `"rb"` and `"wb"` are accepted. `close()` performs the atomic publish
(`fsync` → `dereg_fd` → `close` → `rename`); `flush()` writes buffered bytes to the
hidden `.t3fs.tmp.*` file without publishing it. `fileno()` raises
`io.UnsupportedOperation`.

### Safetensors

```python
import torch
from torch_3fs import safetensors as t3st

t3st.save_file({"embed": torch.randn(4096, 4096)}, "/3fs/model.safetensors",
               metadata={"format": "pt"})
state = t3st.load_file("/3fs/model.safetensors", device="cpu", pin_memory=False)
```

The saver validates shared underlying storage (including disjoint views), stages GPU or
non-contiguous tensors to contiguous CPU views, pads the JSON header with `0x20`, and
writes via the 4 MiB-aligned range API. The loader validates header bounds and contiguous
tensor coverage, supports the full safetensors dtype set, and accepts an optional
`config=EngineConfig(...)` keyword argument.

Drop-in integration for Hugging Face `Trainer` / `Accelerate` (intercepts
`safetensors.torch.save_file`, `save_model`, and `load_file`; lazy `safe_open` slicing is
not intercepted):

```python
from torch_3fs.safetensors import patch_safetensors

with patch_safetensors():                  # or patch = patch_safetensors(); ...; patch.unpatch()
    trainer.save_model("/3fs/ckpt")        # save_file / save_model / load_file are intercepted
```

### PyTorch Distributed Checkpoint (DCP)

```python
import torch.distributed.checkpoint as dcp
from torch_3fs import dcp as t3dcp

writer = t3dcp.ThreeFsFileSystemWriter("/3fs/checkpoint", thread_count=4)
dcp.save(state_dict=state, storage_writer=writer,
         checkpoint_id="/3fs/checkpoint", no_dist=True)

reader = t3dcp.ThreeFsFileSystemReader("/3fs/checkpoint")
dcp.load(state_dict=target, storage_reader=reader,
         checkpoint_id="/3fs/checkpoint", no_dist=True)
```

`sync_files=True` is rejected because `ThreeFsBufferedWriter.close()` already performs
`fsync + rename` and does not expose a file descriptor.

### DeepSpeed

```python
from torch_3fs.deepspeed import ThreeFsCheckpointEngine

engine = ThreeFsCheckpointEngine()
engine.create("step-1000")
engine.save(state_dict, "/3fs/ckpt/step-1000.pt")
state_dict = engine.load("/3fs/ckpt/step-1000.pt")
engine.commit("step-1000")
```

## Configuration

`EngineConfig` accepts the following fields; each may also be set through the
corresponding environment variable when `config=None`.

| Field | Environment variable | Default | Range / notes |
| :--- | :--- | :--- | :--- |
| `num_workers` | `TORCH_3FS_WORKERS` | `4` | `1..=64`; USRBIO worker threads per mount pool |
| `iov_bytes` | `TORCH_3FS_IOV_BYTES` | `32MiB` | `4MiB..=512MiB`, multiple of `4096` |
| `ior_entries` | `TORCH_3FS_IOR_ENTRIES` | `1024` | `16..=65536`; usable slots per ring |
| `slice_bytes` | `TORCH_3FS_SLICE_BYTES` | `4MiB` | `256KiB..=iov_bytes`, multiple of `4096` |
| `stream_buffer_bytes` | `TORCH_3FS_STREAM_BUF` | `16MiB` | `1MiB..=128MiB` |
| `min_usrbio_bytes` | `TORCH_3FS_MIN_USRBIO` | `64KiB` | Smaller reads use a local `pread` fast path |
| `io_timeout_ms` | `TORCH_3FS_TIMEOUT_MS` | `60000` | `100..=600000` |
| `shutdown_drain_ms` | `TORCH_3FS_DRAIN_MS` | `5000` | `0..=600000`; grace deadline after timeout |
| `fallback_posix` | `TORCH_3FS_FALLBACK_POSIX` | `true` | Only for missing library, `NotOn3fs`, or resource exhaustion |
| `force_fsync_ioctl` | `TORCH_3FS_FORCE_FSYNC` | `false` | Use `ioctl(fd, HF3FS_IOC_FSYNC)` instead of `fsync` |
| `forbid_read_holes` | `TORCH_3FS_FORBID_HOLES` | `true` | Adds `HF3FS_IOR_FORBID_READ_HOLES` on vnext read rings |
| `numa_node` | `TORCH_3FS_NUMA_NODE` | `-1` | NUMA affinity passed to iov/ior creation |
| `lib_path` | `TORCH_3FS_LIB_PATH` | `None` | Explicit `libhf3fs_api_shared.so` path; falls back to `LANCE_3FS_LIB_PATH` |

`torch_3fs.probe_environment(path=None, lib_path=None)` reports library availability, ABI
generation, mount detection, `/dev/shm` capacity, the default configuration, and the
`effective_config` parsed from the environment.

## Fork Safety

USRBIO rings, worker threads, and registered-fd tables are process-local and not safe to
inherit across `fork()`. Handles created before a fork reject use in the child with an
error containing `spawn` guidance; child cleanup clears only the child's own registered-fd
state. For multi-process PyTorch workloads (`DataLoader`, distributed launch helpers), use
`multiprocessing_context="spawn"` and re-create `EngineConfig`/handles per process.

## Development and Testing

```bash
# Rust formatting, lints, and tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Python extension and gates
maturin develop
pytest -v python/tests
```

The Python test suite runs on CPU without a 3FS installation by exercising the POSIX
fallback, and covers `torch.save` streams, safetensors interoperability with the official
`safetensors` package, DCP save/async_save/load hooks, DeepSpeed protocol compatibility
(including a no-DeepSpeed fallback), fork rejection, and spawn workers with pickled
`EngineConfig`.

### Validation Scope & Known Limitations

- **CPU-verified I/O data plane; GPU staging paths pending hardware E2E**: Both GitHub Actions CI and the 5-node 3FS `vnext` + 25G eRDMA benchmarks (`ecs.c9i.4xlarge`, `torch 2.9.1+cpu`) validate CPU tensor and buffer I/O end to end. While `torch_3fs.safetensors` implements automatic GPU-to-CPU tensor staging on save and `pin_memory` + `non_blocking` H2D transfers on load, those CUDA-specific branches have not yet been benchmarked end to end on multi-GPU nodes.
- **Adapter-level framework verification**:
  - **PyTorch DCP (`FSDP2` / `TorchTitan`)**: Verified against `dcp.save`, `dcp.async_save`, and `dcp.load` (single-process canary + 4-rank `mp.spawn` / `gloo` distributed runs on 3FS `vnext`), rather than full multi-GPU FSDP2 training loops.
  - **DeepSpeed**: Verified against the `CheckpointEngine` protocol (`deepspeed==0.20.4` and zero-dependency fallback). To activate it inside a full DeepSpeed ZeRO training job, pass or register `ThreeFsCheckpointEngine` as the engine's checkpoint backend.
  - **Hugging Face `Trainer` / `Accelerate`**: Can be enabled in one line with `torch_3fs.safetensors.patch_safetensors()` (intercepts `safetensors.torch.save_file` / `save_model` / `load_file`, and rebinds existing aliases in imported `transformers*` / `accelerate*` / `peft*` modules; lazy `safe_open` slicing is not intercepted). `torch.save` is not monkey-patched; use `torch_3fs.open`. **Megatron-LM** can route `megatron.core.dist_checkpointing` through the PyTorch DCP backend.

## Benchmarks

Real-cluster T-M3 measurements on Alibaba Cloud (5 nodes, 25G eRDMA on `eth0`,
3FS `vnext` branch commit `20e7166`, Ubuntu 24.04, kernel `6.8.0-151-generic`):

- **Cluster**: `client` `ecs.c9i.4xlarge` (16 vCPU / 32 GiB, 200 GiB data disk) +
  `storage1-3` and `meta` `ecs.c9i.4xlarge` (500 GiB ESSD data disks each).
  3FS layout: 16 CRAQ chains x 3 targets, `chain_len=3`, `sync_when_write=true`,
  chunk 512 KiB, stripe 16. Patched eRDMA module `compat_mode=1` on `eth0`.
- **Client env**: CPU-only `torch==2.9.1`, `safetensors==0.8.0`, `numpy==2.6.0`,
  `torch_3fs==0.1.0` (`abi_generation=vnext`), `TORCH_3FS_FALLBACK_POSIX=0`.
- **Method**: `scripts/bench_torch_3fs.py --real-3fs`, 4 GiB payload (DCP: 4 ranks x
  2 GiB, `thread_count=2` on both sides), 3 reps, page caches dropped on all 5 nodes
  before each measured operation, all FUSE baselines explicitly `fsync` before the
  timer stops. Reported values are medians; CPU is `RUSAGE_SELF` (sum of ranks for
  DCP). Latency includes all flush/fsync/rename work.

| Case | FUSE baseline | torch-3fs | Speedup | Client CPU change |
| :--- | ---: | ---: | ---: | ---: |
| W1 Safetensors save (4 GiB) | 56.76 s (72 MiB/s) | 12.77 s (321 MiB/s) | 4.44x | -44.2% |
| W1 Safetensors load (4 GiB) | 3.68 s (1113 MiB/s) | 1.61 s (2552 MiB/s) | 2.29x | -84.9% |
| W2 DCP save (4 x 2 GiB, sync) | 15.69 s (522 MiB/s) | 15.89 s (516 MiB/s) | 0.99x | +5.7% |
| W2 DCP async_save (4 x 2 GiB) | 16.10 s (509 MiB/s) | 15.67 s (523 MiB/s) | 1.03x | +2.7% |
| W2 DCP load (4 x 2 GiB) | 7.70 s (1064 MiB/s) | 3.35 s (2444 MiB/s) | 2.30x | +23.1% |
| W3 `torch.save` (4 GiB) | 46.37 s (88 MiB/s) | 17.46 s (235 MiB/s) | 2.66x | -4.5% |
| W3 `torch.load` (4 GiB) | 14.22 s (288 MiB/s) | 3.21 s (1277 MiB/s) | 4.43x | +6.2% |
| W3 `ThreeFsCheckpointEngine` save | 63.40 s (65 MiB/s) | 19.05 s (215 MiB/s) | 3.33x | -4.4% |
| W3 `ThreeFsCheckpointEngine` load | 15.07 s (272 MiB/s) | 2.94 s (1395 MiB/s) | 5.13x | +7.6% |

Notes:

- `group_batches` stripes batches across `num_workers` when the payload fits in one
  `iov_bytes` window. With the default 16 MiB stream buffer and 4 workers this cuts
  `torch.save` write time from ~46 s (single active worker, ~88 MiB/s) to ~17.5 s
  (~235 MiB/s), and raises `ThreeFsCheckpointEngine` reads from ~1.2 to ~1.4 GiB/s.
- DCP writes are bounded by the 3-replica storage write path (~520 MiB/s aggregate in
  both backends); CRAQ replication and per-operation fsync dominate, so stream-level
  optimizations do not move this number much. `async_save` caller blocking is ~0.3 s
  on both sides (~15.7-16.1 s total persistence).
- Ablation (4 GiB W1 payload, `num_workers` 1/2/4/8): save throughput scales
  92 -> 195 -> 329 -> 486 MiB/s (5.3x at 8 workers) and load scales
  1311 -> 2527 -> 2740 -> 2848 MiB/s. `slice_bytes` 1 MiB vs 4 MiB and
  `force_fsync_ioctl` false vs true differ by ~1-3% (within run noise).
- Cold engine init (`UsrBioEngine` pool + `/dev/shm` + fd/MR registration) is ~67 ms;
  after `shutdown_engines()` `/dev/shm` delta is 0 KB and no `.t3fs.tmp.*` files remain.
- A 4 GiB single-file read reaches ~2.5-2.8 GiB/s, close to the 25G eRDMA effective line
  rate (~2.8 GiB/s with protocol overhead); writes are limited by the 3-replica storage
  data path rather than the client NIC.

Raw artifacts for this run (`raw.jsonl`, `summary.md`, `runtime_meta.json`)
were produced by `scripts/bench_torch_3fs.py` and are kept locally under
`bench-results/tm3-live-05/` (git-ignored).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
