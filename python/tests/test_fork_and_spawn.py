# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
import textwrap


def _run_script(tmp_path, name: str, source: str) -> None:
    script = tmp_path / name
    script.write_text(textwrap.dedent(source))
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"script failed rc={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_fork_inherited_writer_guard_and_parent_survival(tmp_path):
    _run_script(
        tmp_path,
        "fork_guard.py",
        f"""
        import os
        from pathlib import Path
        import torch_3fs

        root = Path({os.fspath(tmp_path)!r}) / "fork_case"
        root.mkdir()
        path = root / "data.bin"
        writer = torch_3fs.open(path, "wb")
        writer.write(b"parent-prefork")
        writer.flush()
        tmp_files = [p for p in root.iterdir() if p.name.startswith(".t3fs.tmp.")]
        assert len(tmp_files) == 1
        tmp_before = tmp_files[0]

        pid = os.fork()
        if pid == 0:
            try:
                writer.write(b"child-should-fail")
                os._exit(21)
            except RuntimeError as exc:
                if "spawn" not in str(exc):
                    os._exit(22)
            # Child must not remove the parent's temporary file.
            if not tmp_before.exists():
                os._exit(23)
            os._exit(0)

        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
        assert tmp_before.exists(), "child removed parent's tmp file"
        writer.write(b"-parent-continued")
        writer.close()
        assert path.read_bytes() == b"parent-prefork-parent-continued"
        assert not tmp_before.exists()
        with torch_3fs.open(path, "rb") as reader:
            assert reader.read() == b"parent-prefork-parent-continued"
        print("ok")
        """,
    )


def test_spawn_workers_safe(tmp_path):
    _run_script(
        tmp_path,
        "spawn_workers.py",
        f"""
        import multiprocessing
        from pathlib import Path
        import torch_3fs

        ROOT = Path({os.fspath(tmp_path)!r}) / "spawn_case"

        import pickle

        def worker(idx, cfg):
            src = ROOT / "parent.bin"
            dst = ROOT / f"worker-{{idx}}.bin"
            with torch_3fs.open(src, "rb", config=cfg) as r:
                data = r.read()
            with torch_3fs.open(dst, "wb", config=cfg) as w:
                w.write(data + f"-{{idx}}".encode())
            with torch_3fs.open(dst, "rb", config=cfg) as r:
                return r.read()

        if __name__ == "__main__":
            ROOT.mkdir()
            cfg = torch_3fs.EngineConfig(num_workers=1, stream_buffer_bytes=1024 * 1024)
            assert pickle.loads(pickle.dumps(cfg)) == cfg
            assert repr(cfg).startswith("EngineConfig(")
            with torch_3fs.open(ROOT / "parent.bin", "wb", config=cfg) as w:
                w.write(b"payload")
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=2) as pool:
                results = pool.starmap(worker, [(0, cfg), (1, cfg)])
            assert results == [b"payload-0", b"payload-1"], results
            print("ok")
        """,
    )
