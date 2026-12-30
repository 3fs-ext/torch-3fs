#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""T-M3 torch-3fs benchmark driver (v2).

Runs the W1-W4 benchmark matrix comparing the FUSE POSIX baseline against
torch-3fs USRBIO on a real 3FS vnext mount (`--real-3fs`), or exercises the
full code path locally with a reduced payload and POSIX fallback
(`--mock-local`).

See the T-M3 benchmark plan document (local `torch-3fs-doc/`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

MiB = 1024 * 1024
KiB = 1024
DEFAULT_REAL_BENCH_DIR = "/mnt/3fs/bench_torch"
DEFAULT_REAL_LIB_PATH = "/opt/3fs/lib/libhf3fs_api_shared.so"


def die(message: str) -> "NoReturn":  # noqa: F821
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


# ---------------------------------------------------------------------------
# Process / system metrics
# ---------------------------------------------------------------------------

def proc_cpu_ms() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return (r.ru_utime + r.ru_stime) * 1000.0


def proc_minflt() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def shm_used_bytes() -> int:
    try:
        st = os.statvfs("/dev/shm")
    except OSError:
        return 0
    return (st.f_blocks - st.f_bfree) * st.f_frsize


class FuseDaemonProbe:
    """Reads cumulative CPU time of the 3FS FUSE daemon from /proc/<pid>/stat."""

    def __init__(self, name: str | None):
        self.name = name
        self.pid = self._find()

    def _find(self) -> int | None:
        if not self.name:
            return None
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                comm = Path(f"/proc/{entry}/comm").read_text().strip()
            except OSError:
                continue
            if comm == self.name or comm.startswith(self.name):
                return int(entry)
        return None

    def cpu_ms(self) -> float | None:
        if self.pid is None:
            return None
        try:
            raw = Path(f"/proc/{self.pid}/stat").read_text()
        except OSError:
            self.pid = self._find()
            if self.pid is None:
                return None
            try:
                raw = Path(f"/proc/{self.pid}/stat").read_text()
            except OSError:
                return None
        rparen = raw.rfind(")")
        fields = raw[rparen + 2 :].split()
        # field 3 is fields[0]; utime (field 14) -> fields[11], stime -> fields[12]
        ticks = int(fields[11]) + int(fields[12])
        return ticks * 1000.0 / os.sysconf("SC_CLK_TCK")


# ---------------------------------------------------------------------------
# Cache dropping
# ---------------------------------------------------------------------------

def run_drop_caches(cfg: dict) -> None:
    """Drop page caches on all 5 nodes according to the configured method."""
    if cfg.get("mock_local"):
        return
    cmd = cfg.get("cmd")
    if cmd:
        subprocess.run(["bash", "-lc", cmd], check=True, capture_output=True, text=True)
        return
    storage_ips = cfg.get("storage_ips") or []
    meta_ip = cfg.get("meta_ip")
    nodes = list(storage_ips)
    if meta_ip:
        nodes.append(meta_ip)
    key = cfg.get("ssh_key")
    user = cfg.get("ssh_user", "root")
    if not key or not nodes:
        raise RuntimeError("real-3fs drop caches requires --drop-caches-cmd or --storage-ips + --ssh-key")
    local_drop = "sync; echo 3 > /proc/sys/vm/drop_caches"
    subprocess.run(["bash", "-lc", local_drop], check=True, capture_output=True, text=True)
    for ip in nodes:
        ssh_cmd = [
            "ssh",
            "-i",
            key,
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=20",
            f"{user}@{ip}",
            local_drop,
        ]
        subprocess.run(ssh_cmd, check=True, capture_output=True, text=True)


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------

def build_safetensors_payload(payload_mib: int, seed: int = 1234) -> dict:
    import torch

    total_bytes = payload_mib * MiB
    if total_bytes < 64 * 1024:
        raise ValueError("payload too small")
    n_tensors = 64
    small_counts = [17, 31, 47, 63, 127, 257, 509, 1021]  # 8 small, odd element counts
    small_bytes = sum(c * 2 for c in small_counts)
    big_slots = n_tensors - len(small_counts)  # 56
    remaining_bytes = total_bytes - small_bytes
    if remaining_bytes < big_slots * 2048:
        raise ValueError("payload too small for 56 big tensors")
    remaining_elems = remaining_bytes // 2
    base = (remaining_elems // big_slots) // 1024 * 1024
    leftover = remaining_elems - base * big_slots

    tensors: dict = {}
    big_idx = 0
    small_idx = 0
    for i in range(n_tensors):
        name = f"blk_{i:02d}"
        if i % 8 == 0:
            c = small_counts[small_idx]
            small_idx += 1
            shape = (c,)
            g = torch.Generator().manual_seed(seed + i)
            tensors[f"{name}_norm"] = torch.randn(shape, generator=g, dtype=torch.bfloat16)
        else:
            if big_idx == 0:
                c = base + leftover
                shape = (c,)
            else:
                c = base
                shape = (c // 1024, 1024)
            big_idx += 1
            g = torch.Generator().manual_seed(seed + i)
            tensors[f"{name}_weight"] = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    if total != total_bytes:
        raise AssertionError(f"payload size mismatch: {total} != {total_bytes}")
    return tensors


def build_torch_state(payload_mib: int, seed: int = 2024) -> dict:
    import argparse as _argparse

    import torch

    total_bytes = payload_mib * MiB
    weights_bytes = (total_bytes * 3 // 4) // 16 * 16
    optim_bytes = total_bytes - weights_bytes
    n_w, n_o = 8, 4
    w_elems_total = weights_bytes // 2
    w_per = (w_elems_total // n_w) // 1024 * 1024
    w_left = w_elems_total - w_per * n_w
    o_elems_total = optim_bytes // 4
    o_per = (o_elems_total // n_o) // 1024 * 1024
    o_left = o_elems_total - o_per * n_o

    state: dict = {
        "metadata": _argparse.Namespace(step=42, tag="t-m3", notes={"fmt": "torch.save"}),
    }
    for i in range(n_w):
        elems = w_per + (w_left if i == 0 else 0)
        shape = (elems,) if i == 0 else (elems // 1024, 1024)
        g = torch.Generator().manual_seed(seed + i)
        state[f"model.layer_{i:02d}.weight"] = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    for i in range(n_o):
        elems = o_per + (o_left if i == 0 else 0)
        shape = (elems,) if i == 0 else (elems // 1024, 1024)
        g = torch.Generator().manual_seed(seed + 100 + i)
        state[f"optim.state_{i:02d}.exp_avg"] = torch.randn(shape, generator=g, dtype=torch.float32)
    return state


def payload_bytes(obj: dict) -> int:
    import torch

    return sum(v.numel() * v.element_size() for v in obj.values() if isinstance(v, torch.Tensor))


def verify_tensors(loaded: dict, expected: dict, sample_limit_bytes: int = 64 * MiB) -> None:
    """Verify loaded tensors bit-exactly (full for small payloads, sampled for large)."""
    import torch

    total = payload_bytes(expected)
    full = total <= sample_limit_bytes
    for key, exp in expected.items():
        if key not in loaded:
            raise AssertionError(f"missing key in loaded result: {key}")
        got = loaded[key]
        if not isinstance(exp, torch.Tensor):
            if got != exp:
                raise AssertionError(f"metadata mismatch for {key}: {got!r} != {exp!r}")
            continue
        if got.dtype != exp.dtype or tuple(got.shape) != tuple(exp.shape):
            raise AssertionError(f"dtype/shape mismatch for {key}")
        if full:
            if not torch.equal(got, exp):
                raise AssertionError(f"data mismatch for {key}")
        else:
            n = exp.numel()
            step = min(n, 4096)
            if not torch.equal(got.reshape(-1)[:step], exp.reshape(-1)[:step]):
                raise AssertionError(f"data mismatch (head sample) for {key}")
            if n > step and not torch.equal(got.reshape(-1)[-step:], exp.reshape(-1)[-step:]):
                raise AssertionError(f"data mismatch (tail sample) for {key}")


def engine_config_dict(cfg) -> dict:
    out = {}
    for key in ("num_workers", "slice_bytes", "force_fsync_ioctl", "fallback_posix"):
        try:
            out[key] = getattr(cfg, key)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Benchmark recorder
# ---------------------------------------------------------------------------

class Bench:
    def __init__(self, args: argparse.Namespace, probe: dict, drop_cfg: dict):
        self.args = args
        self.probe = probe
        self.drop_cfg = drop_cfg
        self.args.out_dir.mkdir(parents=True, exist_ok=True)
        self.args.bench_dir.mkdir(parents=True, exist_ok=True)
        self.raw_path = self.args.out_dir / "raw.jsonl"
        self.raw_path.write_text("", encoding="utf-8")
        self.fuse = FuseDaemonProbe(args.fuse_daemon_name)

    # -- raw recording -----------------------------------------------------
    def write_record(self, rec: dict) -> None:
        rec.setdefault("timestamp", time.time())
        with open(self.raw_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # -- cache / fuse helpers ---------------------------------------------
    def maybe_drop(self) -> None:
        run_drop_caches(self.drop_cfg)

    def fuse_ms(self) -> float | None:
        return self.fuse.cpu_ms() if self.fuse is not None else None

    # -- single-process measurement ---------------------------------------
    def measure(self, group, case, backend, rep, fn, nbytes, config_dict=None):
        self.maybe_drop()
        fuse0 = self.fuse_ms()
        c0 = proc_cpu_ms()
        m0 = proc_minflt()
        t0 = time.perf_counter()
        value, extra = fn()
        t1 = time.perf_counter()
        c1 = proc_cpu_ms()
        m1 = proc_minflt()
        fuse1 = self.fuse_ms()
        elapsed_ms = (t1 - t0) * 1000.0
        rec = {
            "kind": "round",
            "group": group,
            "case": case,
            "backend": backend,
            "rep": rep,
            "elapsed_ms": elapsed_ms,
            "elapsed_max_ms": elapsed_ms,
            "throughput_mib_s": (nbytes / (elapsed_ms / 1000.0) / MiB) if elapsed_ms > 0 else None,
            "bytes": nbytes,
            "client_cpu_ms": c1 - c0,
            "minflt_delta": m1 - m0,
            "fuse_daemon_cpu_ms": None if fuse0 is None or fuse1 is None else fuse1 - fuse0,
        }
        if config_dict:
            rec["config"] = config_dict
        if extra:
            rec.update(extra)
        self.write_record(rec)
        return value, rec

    def measure_cold_init(self, group: str, case: str, config=None) -> dict:
        self.maybe_drop()
        import torch_3fs

        path = self.args.bench_dir / f".cold_init_{case.replace(':', '_').replace('=', '_')}.bin"
        c0 = proc_cpu_ms()
        m0 = proc_minflt()
        t0 = time.perf_counter()
        with torch_3fs.open(path, "wb", config=config) as w:
            w.write(b"\0" * (2 * MiB))
        with torch_3fs.open(path, "rb", config=config) as r:
            r.read()
        t1 = time.perf_counter()
        c1 = proc_cpu_ms()
        m1 = proc_minflt()
        try:
            path.unlink()
        except OSError:
            pass
        elapsed_ms = (t1 - t0) * 1000.0
        rec = {
            "kind": "cold_init",
            "group": group,
            "case": case,
            "backend": "torch_3fs",
            "rep": 0,
            "elapsed_ms": elapsed_ms,
            "elapsed_max_ms": elapsed_ms,
            "client_cpu_ms": c1 - c0,
            "minflt_delta": m1 - m0,
            "fuse_daemon_cpu_ms": None,
            "bytes": 4 * MiB,
        }
        if config is not None:
            rec["config"] = engine_config_dict(config)
        self.write_record(rec)
        return rec


# ---------------------------------------------------------------------------
# W1: safetensors
# ---------------------------------------------------------------------------

def run_w1(bench: Bench, tensors: dict, bench_dir: Path, case_suffix: str = "") -> None:
    import torch
    import torch_3fs
    from torch_3fs import safetensors as t3st

    official_st = __import__("safetensors.torch", fromlist=["*"])
    total = payload_bytes(tensors)

    for backend in ("fuse", "torch_3fs"):
        for rep in range(1, bench.args.reps + 1):
            path = bench_dir / f"w1_{backend}{case_suffix}.safetensors"

            def do_save():
                if backend == "fuse":
                    official_st.save_file(tensors, os.fspath(path))
                    fd = os.open(os.fspath(path), os.O_RDWR)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                else:
                    t3st.save_file(tensors, os.fspath(path))
                return None, {}

            bench.measure(
                "W1", f"safetensors_save{case_suffix}", backend, rep, do_save, total
            )

            def do_load():
                if backend == "fuse":
                    loaded = official_st.load_file(os.fspath(path))
                    # Touch every tensor inside the timed window so mmap lazy
                    # page-in is accounted for.
                    for t in loaded.values():
                        try:
                            _ = t.view(torch.int16).sum()
                        except Exception:
                            _ = t.to(torch.float32).sum()
                else:
                    loaded = t3st.load_file(os.fspath(path))
                return loaded, {}

            loaded, _ = bench.measure(
                "W1", f"safetensors_load{case_suffix}", backend, rep, do_load, total
            )
            if rep == 1:
                verify_tensors(loaded, tensors)
            del loaded
            gc.collect()
            try:
                path.unlink()
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# W2: PyTorch DCP (multi-process gloo)
# ---------------------------------------------------------------------------

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _dcp_worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    per_rank_mib: int,
    bench_dir: str,
    results_dir: str,
    drop_cfg: dict,
) -> None:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter

    import torch_3fs  # noqa: F401
    from torch_3fs import dcp as t3dcp

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ckpt = Path(bench_dir) / f"dcp_{backend}_ckpt"
        async_ckpt = Path(bench_dir) / f"dcp_{backend}_async_ckpt"

        keys = [f"rank{rank:02d}_weight_{i}" for i in range(4)]
        total_elems = per_rank_mib * MiB // 2  # bf16 elements
        base = (total_elems // len(keys)) // 1024 * 1024
        left = total_elems - base * len(keys)
        state = {}
        for i, key in enumerate(keys):
            elems = base + (left if i == 0 else 0)
            shape = (elems,) if i == 0 else (elems // 1024, 1024)
            g = torch.Generator().manual_seed(1000 + rank * 10 + i)
            state[key] = torch.randn(shape, generator=g, dtype=torch.bfloat16)

        # Warm up this resident rank process before any timed window: triggers
        # EngineRegistry (/dev/shm rings + ibv_reg_mr) initialization once per
        # rank, matching a long-lived torchrun training process.
        warm_path = Path(bench_dir) / f".dcp_warm_{backend}_rank{rank}.bin"
        with torch_3fs.open(warm_path, "wb") as wf:
            wf.write(b"\0" * (4 * MiB))
        with torch_3fs.open(warm_path, "rb") as rf:
            rf.read()
        try:
            warm_path.unlink()
        except OSError:
            pass
        dist.barrier()

        def drop_and_barrier():
            dist.barrier()
            if rank == 0:
                run_drop_caches(drop_cfg)
            dist.barrier()

        def make_writer(ckpt_path: Path):
            if backend == "fuse":
                return FileSystemWriter(
                    ckpt_path,
                    single_file_per_rank=True,
                    sync_files=True,
                    thread_count=2,
                )
            return t3dcp.ThreeFsFileSystemWriter(
                ckpt_path,
                single_file_per_rank=True,
                thread_count=2,
            )

        results: dict = {}

        # --- dcp_save ---
        drop_and_barrier()
        writer = make_writer(ckpt)
        c0 = proc_cpu_ms()
        m0 = proc_minflt()
        t0 = time.perf_counter()
        dcp.save(state_dict=state, storage_writer=writer, checkpoint_id=ckpt)
        t1 = time.perf_counter()
        c1 = proc_cpu_ms()
        m1 = proc_minflt()
        results["dcp_save"] = {
            "elapsed_ms": (t1 - t0) * 1000.0,
            "cpu_ms": c1 - c0,
            "minflt": m1 - m0,
        }

        # --- dcp_async_save ---
        drop_and_barrier()
        writer2 = make_writer(async_ckpt)
        c0 = proc_cpu_ms()
        m0 = proc_minflt()
        t0 = time.perf_counter()
        fut = dcp.async_save(
            state_dict=state, storage_writer=writer2, checkpoint_id=async_ckpt
        )
        caller_block_ms = (time.perf_counter() - t0) * 1000.0
        fut.result()
        t1 = time.perf_counter()
        c1 = proc_cpu_ms()
        m1 = proc_minflt()
        results["dcp_async_save"] = {
            "elapsed_ms": (t1 - t0) * 1000.0,
            "caller_block_ms": caller_block_ms,
            "cpu_ms": c1 - c0,
            "minflt": m1 - m0,
        }

        # --- dcp_load ---
        drop_and_barrier()
        out = {key: torch.empty_like(val) for key, val in state.items()}
        if backend == "fuse":
            reader = FileSystemReader(ckpt)
        else:
            reader = t3dcp.ThreeFsFileSystemReader(ckpt)
        c0 = proc_cpu_ms()
        m0 = proc_minflt()
        t0 = time.perf_counter()
        dcp.load(state_dict=out, storage_reader=reader, checkpoint_id=ckpt)
        t1 = time.perf_counter()
        c1 = proc_cpu_ms()
        m1 = proc_minflt()

        valid = True
        for key, expected in state.items():
            got = out[key]
            if got.dtype != expected.dtype or got.shape != expected.shape:
                valid = False
                break
            flat_g = got.reshape(-1)
            flat_e = expected.reshape(-1)
            n = flat_e.numel()
            step = min(n, 4096)
            if not torch.equal(flat_g[:step], flat_e[:step]) or not torch.equal(
                flat_g[-step:], flat_e[-step:]
            ):
                valid = False
                break
        results["dcp_load"] = {
            "elapsed_ms": (t1 - t0) * 1000.0,
            "cpu_ms": c1 - c0,
            "minflt": m1 - m0,
            "valid": valid,
        }
        results["rank"] = rank
        results["world_size"] = world_size
        Path(results_dir, f"rank_{rank}.json").write_text(
            json.dumps(results), encoding="utf-8"
        )
        dist.barrier()
        if rank == 0:
            for d in (ckpt, async_ckpt):
                shutil.rmtree(d, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def run_w2(bench: Bench, bench_dir: Path) -> None:
    import torch.multiprocessing as mp

    ranks = bench.args.dcp_ranks
    per_rank_mib = bench.args.dcp_per_rank_mib
    total_bytes = ranks * per_rank_mib * MiB
    results_root = bench.args.out_dir / "_dcp_results"

    for backend in ("fuse", "torch_3fs"):
        for rep in range(1, bench.args.reps + 1):
            results_dir = results_root / f"{backend}_rep{rep}"
            shutil.rmtree(results_dir, ignore_errors=True)
            results_dir.mkdir(parents=True)
            port = free_port()
            fuse0 = bench.fuse_ms()
            mp.spawn(
                _dcp_worker,
                args=(
                    ranks,
                    port,
                    backend,
                    per_rank_mib,
                    os.fspath(bench_dir),
                    os.fspath(results_dir),
                    bench.drop_cfg,
                ),
                nprocs=ranks,
                join=True,
            )
            fuse1 = bench.fuse_ms()
            rank_results = []
            for rank in range(ranks):
                path = results_dir / f"rank_{rank}.json"
                if not path.is_file():
                    raise RuntimeError(f"missing DCP rank result: {path}")
                rank_results.append(json.loads(path.read_text(encoding="utf-8")))

            for op in ("dcp_save", "dcp_async_save", "dcp_load"):
                per = [r[op] for r in rank_results]
                elapsed_max = max(p["elapsed_ms"] for p in per)
                rec = {
                    "kind": "round",
                    "group": "W2",
                    "case": op,
                    "backend": backend,
                    "rep": rep,
                    "elapsed_ms": elapsed_max,
                    "elapsed_max_ms": elapsed_max,
                    "throughput_mib_s": (
                        total_bytes / (elapsed_max / 1000.0) / MiB
                        if elapsed_max > 0
                        else None
                    ),
                    "bytes": total_bytes,
                    "client_cpu_ms": sum(p["cpu_ms"] for p in per),
                    "minflt_delta": sum(p["minflt"] for p in per),
                    "fuse_daemon_cpu_ms": (
                        None if fuse0 is None or fuse1 is None else fuse1 - fuse0
                    ),
                    "dcp_ranks": ranks,
                    "per_rank_bytes": per_rank_mib * MiB,
                }
                if op == "dcp_async_save":
                    rec["caller_block_ms"] = max(p["caller_block_ms"] for p in per)
                    rec["total_persist_ms"] = elapsed_max
                if op == "dcp_load":
                    rec["valid"] = all(p.get("valid", False) for p in per)
                    if rep == 1 and not rec["valid"]:
                        raise AssertionError(f"DCP load validation failed ({backend})")
                bench.write_record(rec)
            shutil.rmtree(results_dir, ignore_errors=True)
    shutil.rmtree(results_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# W3: torch.save / torch_3fs.open / ThreeFsCheckpointEngine
# ---------------------------------------------------------------------------

def run_w3(bench: Bench, state: dict, bench_dir: Path) -> None:
    import torch

    import torch_3fs
    from torch_3fs.deepspeed import ThreeFsCheckpointEngine

    total = payload_bytes(state)

    def native_save(path: Path) -> None:
        with open(path, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())

    def native_load(path: Path) -> dict:
        with open(path, "rb") as f:
            return torch.load(f, weights_only=False)

    def t3_save(path: Path) -> None:
        with torch_3fs.open(path, "wb") as f:
            torch.save(state, f)

    def t3_load(path: Path) -> dict:
        with torch_3fs.open(path, "rb") as f:
            return torch.load(f, weights_only=False)

    def ds_save(path: Path) -> None:
        eng = ThreeFsCheckpointEngine(config_params=None)
        eng.create("t-m3")
        eng.save(state, os.fspath(path))
        eng.commit("t-m3")

    def ds_load(path: Path) -> dict:
        eng = ThreeFsCheckpointEngine(config_params=None)
        return eng.load(os.fspath(path))

    cases = [
        ("torch_save_4g", "torch_load_4g", native_save, native_load, t3_save, t3_load),
        (
            "deepspeed_ckpt_4g_save",
            "deepspeed_ckpt_4g_load",
            native_save,
            native_load,
            ds_save,
            ds_load,
        ),
    ]

    for save_case, load_case, base_save, base_load, exp_save, exp_load in cases:
        for backend in ("fuse", "torch_3fs"):
            for rep in range(1, bench.args.reps + 1):
                path = bench_dir / f"w3_{save_case}_{backend}.pt"
                save_fn = base_save if backend == "fuse" else exp_save
                load_fn = base_load if backend == "fuse" else exp_load

                bench.measure(
                    "W3", save_case, backend, rep, _wrap_fn(save_fn, path), total
                )
                loaded, _ = bench.measure(
                    "W3", load_case, backend, rep, _wrap_value_fn(load_fn, path), total
                )
                if rep == 1:
                    verify_tensors(loaded, state)
                del loaded
                gc.collect()
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass


def _wrap_fn(fn, path):
    def inner():
        fn(path)
        return None, {}

    return inner


def _wrap_value_fn(fn, path):
    def inner():
        return fn(path), {}

    return inner


# ---------------------------------------------------------------------------
# W4: ablation
# ---------------------------------------------------------------------------

def run_w4(bench: Bench, tensors: dict, bench_dir: Path) -> None:
    import torch

    import torch_3fs
    from torch_3fs import safetensors as t3st

    if bench.args.skip_ablation:
        print("[bench] W4 ablation skipped (--skip-ablation)")
        return
    total = payload_bytes(tensors)
    fallback = not bench.args.real_3fs

    configs = []
    for n in (1, 2, 4, 8):
        configs.append(
            ("ablation_workers", f"workers={n}", dict(num_workers=n, slice_bytes=4 * MiB, force_fsync_ioctl=False))
        )
    for sb in (1 * MiB, 4 * MiB):
        configs.append(
            ("ablation_slice", f"slice={sb // MiB}MiB", dict(num_workers=4, slice_bytes=sb, force_fsync_ioctl=False))
        )
    for ff in (False, True):
        configs.append(
            (
                "ablation_force_fsync",
                f"force_fsync_ioctl={ff}",
                dict(num_workers=4, slice_bytes=4 * MiB, force_fsync_ioctl=ff),
            )
        )

    for group, label, params in configs:
        torch_3fs.shutdown_engines()
        cfg = torch_3fs.EngineConfig(
            num_workers=params["num_workers"],
            slice_bytes=params["slice_bytes"],
            force_fsync_ioctl=params["force_fsync_ioctl"],
            fallback_posix=fallback,
        )
        bench.measure_cold_init("W4", f"{group}:{label}", config=cfg)
        path = bench_dir / f"w4_{group}_{label.replace('=', '_')}.safetensors"

        for rep in range(1, bench.args.reps + 1):
            def do_save():
                t3st.save_file(tensors, os.fspath(path), config=cfg)
                return None, {}

            bench.measure(
                "W4",
                f"{group}_save",
                "torch_3fs",
                rep,
                do_save,
                total,
                config_dict=params,
            )

            def do_load():
                return t3st.load_file(os.fspath(path), config=cfg), {}

            loaded, _ = bench.measure(
                "W4",
                f"{group}_load",
                "torch_3fs",
                rep,
                do_load,
                total,
                config_dict=params,
            )
            if rep == 1:
                verify_tensors(loaded, tensors)
            del loaded
            gc.collect()
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        torch_3fs.shutdown_engines()


# ---------------------------------------------------------------------------
# Summary + runtime meta
# ---------------------------------------------------------------------------

def load_records(raw_path: Path) -> list[dict]:
    records = []
    if not raw_path.is_file():
        return records
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def summarize(records: list[dict]) -> dict:
    """Aggregate steady-state round records."""
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for rec in records:
        if rec.get("kind") != "round":
            continue
        key = (rec["group"], rec["case"], rec["backend"])
        grouped.setdefault(key, []).append(rec)

    def agg(items: list[dict]) -> dict:
        def med(field):
            vals = [x[field] for x in items if x.get(field) is not None]
            return statistics.median(vals) if vals else None

        return {
            "n": len(items),
            "elapsed_ms": med("elapsed_ms"),
            "elapsed_max_ms": max((x["elapsed_ms"] for x in items), default=None),
            "throughput_mib_s": med("throughput_mib_s"),
            "client_cpu_ms": med("client_cpu_ms"),
            "minflt_delta": med("minflt_delta"),
            "fuse_daemon_cpu_ms": med("fuse_daemon_cpu_ms"),
            "caller_block_ms": med("caller_block_ms"),
            "total_persist_ms": med("total_persist_ms"),
        }

    return {key: agg(vals) for key, vals in grouped.items()}


def _fmt(value, spec=".2f", suffix=""):
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value}{suffix}"
    return f"{value:{spec}}{suffix}"


def write_summary(records: list[dict], out_path: Path, args: argparse.Namespace) -> None:
    summary = summarize(records)
    cold = [r for r in records if r.get("kind") == "cold_init"]

    lines: list[str] = []
    lines.append("# torch-3fs T-M3 压测结果摘要")
    lines.append("")
    lines.append(f"- 模式：`{'real-3fs' if args.real_3fs else 'mock-local'}`")
    lines.append(f"- 载荷：`--payload-mib {args.payload_mib}`，DCP `{args.dcp_ranks}` Rank × `{args.dcp_per_rank_mib}` MiB，`--reps {args.reps}`")
    lines.append(f"- 清缓存：`{args.drop_caches_mode}`")
    lines.append(f"- 库路径：`{os.environ.get('TORCH_3FS_LIB_PATH', '—')}`")
    lines.append("")

    main_cases = [
        ("W1", "safetensors_save", "Safetensors 写"),
        ("W1", "safetensors_load", "Safetensors 读"),
        ("W2", "dcp_save", "DCP 同步写"),
        ("W2", "dcp_async_save", "DCP 异步写"),
        ("W2", "dcp_load", "DCP 读"),
        ("W3", "torch_save_4g", "torch.save 写"),
        ("W3", "torch_load_4g", "torch.load 读"),
        ("W3", "deepspeed_ckpt_4g_save", "ThreeFsCheckpointEngine 写"),
        ("W3", "deepspeed_ckpt_4g_load", "ThreeFsCheckpointEngine 读"),
    ]
    # Include optional 1-replica dir rows if present.
    for case in sorted({k[1] for k in summary if "1rep" in k[1]}):
        main_cases.append(("W1", case, case))
    # Deduplicate while keeping order.
    seen = set()
    unique_cases = []
    for item in main_cases:
        if item[:2] in seen:
            continue
        seen.add(item[:2])
        unique_cases.append(item)

    lines.append("## 主对比表（中位数 / 最大耗时 / Speedup / Client CPU）")
    lines.append("")
    lines.append(
        "| 用例组 | 子项 | 基线耗时 (ms) | torch-3fs 耗时 (ms) | Speedup | 基线吞吐 (MiB/s) | torch-3fs 吞吐 (MiB/s) | 基线 CPU (ms) | torch-3fs CPU (ms) | CPU 变化 | torch-3fs 最大耗时 (ms) |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for group, case, label in unique_cases:
        base = summary.get((group, case, "fuse"))
        exp = summary.get((group, case, "torch_3fs"))
        if base is None and exp is None:
            continue
        base_elapsed = base["elapsed_ms"] if base else None
        exp_elapsed = exp["elapsed_ms"] if exp else None
        speedup = (
            base_elapsed / exp_elapsed
            if base_elapsed and exp_elapsed and exp_elapsed > 0
            else None
        )
        cpu_change = None
        if base and exp and base["client_cpu_ms"] and exp["client_cpu_ms"] is not None:
            if base["client_cpu_ms"] > 0:
                cpu_change = (exp["client_cpu_ms"] - base["client_cpu_ms"]) / base["client_cpu_ms"] * 100.0
        lines.append(
            "| {g} | {c} | {be} | {ee} | {sp} | {bt} | {et} | {bc} | {ec} | {cc} | {em} |".format(
                g=group,
                c=label,
                be=_fmt(base_elapsed),
                ee=_fmt(exp_elapsed),
                sp=_fmt(speedup, ".2f", "x"),
                bt=_fmt(base["throughput_mib_s"] if base else None, ".1f"),
                et=_fmt(exp["throughput_mib_s"] if exp else None, ".1f"),
                bc=_fmt(base["client_cpu_ms"] if base else None, ".1f"),
                ec=_fmt(exp["client_cpu_ms"] if exp else None, ".1f"),
                cc=_fmt(cpu_change, "+.1f", "%"),
                em=_fmt(exp["elapsed_max_ms"] if exp else None, ".1f"),
            )
        )
    lines.append("")

    # Async save notes
    async_base = summary.get(("W2", "dcp_async_save", "fuse"))
    async_exp = summary.get(("W2", "dcp_async_save", "torch_3fs"))
    if async_base or async_exp:
        lines.append("### DCP async_save 主线程阻塞")
        lines.append("")
        lines.append("| 后端 | caller_block_ms (中位数) | total_persist_ms (中位数) |")
        lines.append("| :--- | ---: | ---: |")
        for name, item in (("基线", async_base), ("torch-3fs", async_exp)):
            if item:
                lines.append(
                    f"| {name} | {_fmt(item['caller_block_ms'], '.1f')} | {_fmt(item['total_persist_ms'], '.1f')} |"
                )
        lines.append("")

    # W4 ablation tables
    ablation_cases = sorted(
        {c for (g, c, _b) in summary if g == "W4" and c.startswith("ablation_")}
    )
    if ablation_cases:
        lines.append("## W4 消融结果（torch-3fs，相对该维度首配置）")
        lines.append("")
        for case in ablation_cases:
            # Pair configs by order in which they appear (records preserve order).
            ordered_configs = []
            seen_cfg = set()
            for rec in records:
                if (
                    rec.get("kind") == "round"
                    and rec.get("group") == "W4"
                    and rec.get("case") == case
                ):
                    key = json.dumps(rec.get("config", {}), sort_keys=True)
                    if key not in seen_cfg:
                        seen_cfg.add(key)
                        ordered_configs.append((rec.get("config", {}), rec))
            if not ordered_configs:
                continue
            first_ms = None
            lines.append(f"### {case}")
            lines.append("")
            lines.append(
                "| 配置 | 中位数耗时 (ms) | 吞吐 (MiB/s) | 最大耗时 (ms) | CPU (ms) | 相对首配置 Speedup |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for cfg, _sample in ordered_configs:
                key = json.dumps(cfg, sort_keys=True)
                items = [
                    r
                    for r in records
                    if r.get("kind") == "round"
                    and r.get("group") == "W4"
                    and r.get("case") == case
                    and json.dumps(r.get("config", {}), sort_keys=True) == key
                ]
                if not items:
                    continue
                med_ms = statistics.median(x["elapsed_ms"] for x in items)
                thr_vals = [
                    x["throughput_mib_s"]
                    for x in items
                    if x.get("throughput_mib_s") is not None
                ]
                thr = statistics.median(thr_vals) if thr_vals else None
                if first_ms is None:
                    first_ms = med_ms
                speedup = first_ms / med_ms if med_ms > 0 else None
                cfg_str = ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
                lines.append(
                    f"| `{cfg_str}` | {med_ms:.1f} | {_fmt(thr, '.1f')} | {max(x['elapsed_ms'] for x in items):.1f} | {statistics.median(x['client_cpu_ms'] for x in items):.1f} | {_fmt(speedup, '.2f', 'x')} |"
                )
            lines.append("")

    if cold:
        lines.append("## 冷启动建池（Cold Init）")
        lines.append("")
        lines.append("| 组 | 用例 | 耗时 (ms) | CPU (ms) |")
        lines.append("| :--- | :--- | ---: | ---: |")
        for rec in cold:
            lines.append(
                f"| {rec['group']} | {rec['case']} | {rec['elapsed_ms']:.1f} | {rec['client_cpu_ms']:.1f} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def scan_tmp_files(root: Path) -> list[str]:
    found = []
    if not root.is_dir():
        return found
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.startswith(".t3fs.tmp."):
                found.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(found)


# ---------------------------------------------------------------------------
# Environment / gate
# ---------------------------------------------------------------------------

def setup_environment(args: argparse.Namespace) -> None:
    if args.real_3fs:
        os.environ["TORCH_3FS_FALLBACK_POSIX"] = "0"
        lib = args.lib_path or DEFAULT_REAL_LIB_PATH
        if not os.path.isfile(lib):
            die(f"libhf3fs_api_shared.so not found at {lib}; pass --lib-path")
        os.environ["TORCH_3FS_LIB_PATH"] = lib
    else:
        os.environ["TORCH_3FS_FALLBACK_POSIX"] = "1"


def probe_gate(args: argparse.Namespace) -> dict:
    import torch_3fs

    args.bench_dir.mkdir(parents=True, exist_ok=True)
    probe = torch_3fs.probe_environment(path=os.fspath(args.bench_dir))
    if args.real_3fs:
        if probe.get("lib_loaded") is not True or probe.get("path_on_3fs") is not True:
            die(
                "real-3fs gate failed: require lib_loaded=True and path_on_3fs=True; probe="
                + json.dumps(probe, ensure_ascii=False, indent=2)
            )
    return probe


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="torch-3fs T-M3 benchmark driver (v2)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--real-3fs", action="store_true", help="run on a real 3FS vnext mount")
    mode.add_argument("--mock-local", action="store_true", help="local dry-run with POSIX fallback")

    p.add_argument("--bench-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--payload-mib", type=int, default=None)
    p.add_argument("--dcp-per-rank-mib", type=int, default=None)
    p.add_argument("--dcp-ranks", type=int, default=None)
    p.add_argument("--reps", type=int, default=None)
    p.add_argument("--lib-path", default=None)
    p.add_argument("--drop-caches-cmd", default=None)
    p.add_argument("--storage-ips", default=None)
    p.add_argument("--meta-ip", default=None)
    p.add_argument("--ssh-key", default=None)
    p.add_argument("--ssh-user", default="root")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--extra-1rep-dir", default=None)
    p.add_argument("--fuse-daemon-name", default="hf3fs_fuse_main")
    args = p.parse_args(argv)

    if args.mock_local:
        args.bench_dir = Path(args.bench_dir or "/tmp/torch_3fs_mock_bench")
        args.out_dir = Path(args.out_dir or "bench-results/mock-local")
        args.payload_mib = args.payload_mib or 64
        args.dcp_per_rank_mib = args.dcp_per_rank_mib or 32
        args.dcp_ranks = args.dcp_ranks or 2
        args.reps = args.reps or 2
    else:
        args.bench_dir = Path(args.bench_dir or DEFAULT_REAL_BENCH_DIR)
        args.out_dir = Path(args.out_dir or "bench-results/real")
        args.payload_mib = args.payload_mib or 4096
        args.dcp_per_rank_mib = args.dcp_per_rank_mib or 2048
        args.dcp_ranks = args.dcp_ranks or 4
        args.reps = args.reps or 3

    if args.real_3fs:
        if not args.drop_caches_cmd and not (args.storage_ips and args.ssh_key):
            die("--real-3fs requires --drop-caches-cmd or --storage-ips + --ssh-key")
    if args.reps < 1:
        die("--reps must be >= 1")
    return args


def build_drop_cfg(args: argparse.Namespace) -> dict:
    if args.mock_local:
        return {"mock_local": True}
    return {
        "mock_local": False,
        "cmd": args.drop_caches_cmd,
        "storage_ips": [x.strip() for x in (args.storage_ips or "").split(",") if x.strip()],
        "meta_ip": args.meta_ip,
        "ssh_key": args.ssh_key,
        "ssh_user": args.ssh_user,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    args.drop_caches_mode = "skipped_mock" if args.mock_local else (
        "cmd" if args.drop_caches_cmd else "ssh"
    )

    setup_environment(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_gate(args)
    drop_cfg = build_drop_cfg(args)
    bench = Bench(args, probe, drop_cfg)

    preexisting_tmp = set(scan_tmp_files(args.bench_dir))
    shm_before = shm_used_bytes()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    extra_notes: dict = {}

    import torch
    import safetensors
    import torch_3fs

    try:
        # Global cold init
        bench.measure_cold_init("W0", "engine_init")

        # W1 (+ optional 1-replica dir)
        print(f"[bench] W1 safetensors payload={args.payload_mib} MiB", flush=True)
        tensors = build_safetensors_payload(args.payload_mib)
        run_w1(bench, tensors, args.bench_dir)
        if args.extra_1rep_dir:
            extra_dir = Path(args.extra_1rep_dir)
            if extra_dir.is_dir():
                run_w1(bench, tensors, extra_dir, case_suffix="_1rep")
            else:
                msg = f"extra 1-rep dir not found, skipped: {extra_dir}"
                print(f"[bench] WARN: {msg}", flush=True)
                extra_notes["extra_1rep_dir_skipped"] = msg
        del tensors
        gc.collect()

        # W2
        print(
            f"[bench] W2 DCP ranks={args.dcp_ranks} per_rank={args.dcp_per_rank_mib} MiB",
            flush=True,
        )
        run_w2(bench, args.bench_dir)

        # W3
        print(f"[bench] W3 torch.save/load/deepspeed payload={args.payload_mib} MiB", flush=True)
        state = build_torch_state(args.payload_mib)
        run_w3(bench, state, args.bench_dir)
        del state
        gc.collect()

        # W4
        print("[bench] W4 ablation", flush=True)
        tensors = build_safetensors_payload(args.payload_mib)
        run_w4(bench, tensors, args.bench_dir)
        del tensors
        gc.collect()
    finally:
        torch_3fs.shutdown_engines()
        gc.collect()

    # Post-run audits
    residual_tmp = sorted(set(scan_tmp_files(args.bench_dir)) - preexisting_tmp)
    shm_after = shm_used_bytes()
    records = load_records(bench.raw_path)

    write_summary(records, args.out_dir / "summary.md", args)

    cold_records = [r for r in records if r.get("kind") == "cold_init"]
    global_cold = next((r for r in cold_records if r["group"] == "W0"), None)
    runtime_meta = {
        "mode": "real-3fs" if args.real_3fs else "mock-local",
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "torch_3fs_core_version": probe.get("core_version"),
        "probe_environment": probe,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "env": {
            k: os.environ.get(k)
            for k in (
                "TORCH_3FS_FALLBACK_POSIX",
                "TORCH_3FS_LIB_PATH",
                "LANCE_3FS_LIB_PATH",
                "TORCH_3FS_WORKERS",
                "TORCH_3FS_SLICE_BYTES",
                "TORCH_3FS_FORCE_FSYNC",
            )
        },
        "drop_caches": args.drop_caches_mode,
        "cold_engine_init_ms": global_cold["elapsed_ms"] if global_cold else None,
        "cold_engine_init_cpu_ms": global_cold["client_cpu_ms"] if global_cold else None,
        "shm_used_before_kb": shm_before / KiB,
        "shm_used_after_kb": shm_after / KiB,
        "shm_used_delta_kb": (shm_after - shm_before) / KiB,
        "residual_tmp_files": residual_tmp,
        "residual_tmp_count": len(residual_tmp),
        **extra_notes,
    }
    (args.out_dir / "runtime_meta.json").write_text(
        json.dumps(runtime_meta, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print(f"[bench] summary: {args.out_dir / 'summary.md'}")
    print(f"[bench] runtime_meta: {args.out_dir / 'runtime_meta.json'}")
    print(f"[bench] raw: {bench.raw_path}")
    if residual_tmp:
        print(
            f"ERROR: residual .t3fs.tmp.* files detected: {residual_tmp}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
