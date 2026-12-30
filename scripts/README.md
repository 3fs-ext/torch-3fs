# T-M3 benchmark scripts

`bench_torch_3fs.py` drives the T-M3 benchmark matrix (W1 Safetensors, W2 PyTorch
DCP, W3 `torch.save`/`ThreeFsCheckpointEngine`, W4 ablation) and
`run_t_m3_aliyun.sh` orchestrates local mock runs plus the Aliyun 5-node cluster.

See the T-M3 benchmark plan in `torch-3fs-doc/` (local docs) for the full plan.
Baseline: **3FS vnext branch + Ubuntu 24.04** on all nodes (the old
`3fs_offline_bundle` main snapshot is not supported).

## 1. Local mock run (zero cloud cost)

```bash
# From the torch-3fs repo root
.venv/bin/python scripts/bench_torch_3fs.py --mock-local --out-dir bench-results/mock-local
# or via the orchestrator
scripts/run_t_m3_aliyun.sh --mock-local
```

`--mock-local` uses POSIX fallback (`TORCH_3FS_FALLBACK_POSIX=1`), a reduced
payload (64 MiB, DCP 2 ranks × 32 MiB, 2 reps), and skips cache dropping
(`drop_caches=skipped_mock`). Outputs: `raw.jsonl`, `summary.md`,
`runtime_meta.json`.

## 2. Attach to an existing Ubuntu 24.04 + 3FS vnext cluster

```bash
cat > m3.env <<'EOF'
CLUSTER_MODE=attach
SSH_KEY=/path/to/aliyun-key.pem
SSH_USER=root
CLIENT_PUBLIC_IP=<client public IP>
CLIENT_PRIVATE_IP=10.0.1.5
STORAGE_PRIVATE_IPS=10.0.1.1,10.0.1.2,10.0.1.3
META_PRIVATE_IP=10.0.1.4
EOF
scripts/run_t_m3_aliyun.sh --config m3.env --run-id tm3-attach-01
```

Topology: `client` 10.0.1.5 (200 GiB data disk) + `storage1-3` 10.0.1.1-3
and `meta` 10.0.1.4 (500 GiB each). eRDMA is bound to `eth0` (10.0.1.x); the
second NIC is management only and is not used by 3FS. The image provides the
eRDMA driver; `install_node.sh` still replaces the stock `erdma` package with
the vnext bundle's patched DKMS module built offline.

The attach flow runs the G0 gate before benchmarking (Ubuntu 24.04 on all
nodes, `erdma` `compat_mode=Y`, `rdma link` ACTIVE on `netdev eth0`, `storage_main`,
`foundationdb` 7.1.11, `mgmtd_main`/`meta_main`, client `fuse_main.service`,
`/mnt/3fs` mounted, `/opt/3fs/lib/libhf3fs_api_shared.so` present).

## 3. One-command Spot cluster create + benchmark

```bash
cat > m3-create.env <<'EOF'
CLUSTER_MODE=create
IMAGE_ID=<ubuntu-24.04 image id>
SSH_KEY=/path/to/aliyun-key.pem
ALIYUN_REGION=cn-hangzhou
ALIYUN_ZONE=cn-hangzhou-h
VSWITCH_ID=<vswitch>
SECURITY_GROUP_ID=<sg>
KEY_PAIR_NAME=<keypair>
DATA_DISK_IOPS=30000
# DATA_DISK_EXTRA_ARGS=--BurstingEnabled true   # verify Aliyun API/credits first
MAX_CLUSTER_MINUTES=120
EOF
cp scripts/m3_aliyun.env.example m3-create.env   # edit IMAGE_ID / VSWITCH_ID / SSH_KEY ...
scripts/run_t_m3_aliyun.sh --config m3-create.env --run-id tm3-20261230-01
```

Prerequisites for create mode:

- `IMAGE_ID` must be an **Ubuntu 24.04** image (vnext binaries require
  glibc 2.38/2.39; Ubuntu 22.04 will not run them).
- **Cloud nodes have no outbound internet** (only client gets a public IP and
  there is no proxy). Everything needed on the nodes is prepared locally by
  `scripts/prepare_offline_assets.sh` into `bench-offline/` (configurable via
  `OFFLINE_ASSETS_DIR`) and uploaded by the orchestrator:
  - `wheels.tar`: cp312 x86_64 wheels (`torch==2.9.1+cpu`, `safetensors==0.8.0`,
    `numpy==2.6.0`, `torch_3fs`, and all torch deps) → client installs with
    `pip install --no-index --find-links /data/offline/wheels`.
  - `apt-repo-<kver>.tar`: Ubuntu 24.04 debs for `install_node.sh` runtime
    packages, `build-essential`/`dkms`/`python3-venv`, and
    `linux-headers-<kver>` (downloaded locally once the cluster kernel version
    is known). It is uploaded to all 5 nodes; remote apt sources are backed up
    to `/etc/apt/backup-tm3/` and replaced by `deb [trusted=yes]
    file:/data/offline/apt ./`, then `apt-get install` runs offline so the
    vnext `install_node.sh` and eRDMA DKMS build work without internet.
- If the rented image's kernel version has no `linux-headers-<kver>` in your
  local apt lists, run `sudo apt-get update` locally once and re-run.
- `DATA_DISK_DEVICE` (default `/dev/xvdb`, matching `bench_3fs_cluster.sh`) is
  passed to both lifecycle and vnext install scripts; verify the attached device
  name (`lsblk`) on the rented instances.
- `scripts/m3_aliyun.env.example` is a ready template.

What it does:

1. Builds the `cp311-abi3` wheel locally with `maturin build --release`.
2. Calls `../lance-3fs/scripts/bench_3fs_cluster.sh` only for
   `preflight` and `provision` (plus `destroy` via an `EXIT/INT/TERM` trap
   unless `--keep`), reusing its `state.env`, 120-minute watchdog and cost guard.
3. Prepares offline assets locally, prestages the offline apt repo on all 5
   nodes, then deploys 3FS vnext from `../3fs_offline_bundle_vnext` via
   `scripts/bootstrap_vnext_cluster.sh all` (FDB 7.1.11, vnext configs,
   `fuse_main.service`; `BUILD_ERDMA=1` builds the Ubuntu 24 eRDMA DKMS module
   unless `BUILD_ERDMA=0` with a pre-baked image). It never uses the old
   `RESTORE_3FS_BUNDLE=1` path (which is main-branch only).
4. Runs the G0 gate.
5. Uploads `wheels.tar`, stages the SSH key and a `drop_caches.sh` wrapper on
   the client, creates `/data/bench/.venv-torch3fs` offline with
   `pip install --no-index --find-links /data/offline/wheels torch==2.9.1
   safetensors==0.8.0` plus the built wheel, then runs `bench_torch_3fs.py
   --real-3fs` with `TORCH_3FS_FALLBACK_POSIX=0` and
   `TORCH_3FS_LIB_PATH=/opt/3fs/lib/libhf3fs_api_shared.so`.
6. Pulls `/data/results/torch_3fs_tm3/<run_id>` back to
   `bench-results/<run_id>/` and removes the staged key from the client.

## Useful options

| Option | Notes |
| :--- | :--- |
| `--dry-run` | Print every planned command (wheel build, lifecycle, vnext deploy, G0, venv, benchmark, pull) without executing |
| `--keep` | Keep the created cluster/remote files for debugging |
| `--lance-3fs-dir <path>` | Default `../lance-3fs` |
| `--vnext-bundle-dir <path>` | Default `../3fs_offline_bundle_vnext` |
| `PAYLOAD_MIB`, `DCP_PER_RANK_MIB`, `DCP_RANKS`, `REPS` | Override benchmark payload defaults |
| `SKIP_ABLATION=1` | Skip W4 |
| `EXTRA_1REP_DIR` | Optional 1-replica directory created with a single-target chain table; skipped with a warning if missing |

## Outputs

In `--out-dir` (remote `/data/results/torch_3fs_tm3/<run_id>`):

- `raw.jsonl` — one record per timed round plus `cold_init` records.
- `summary.md` — median/max table with Speedup and client CPU change percent,
  DCP async_save caller-block table, W4 ablation tables and cold-init table.
- `runtime_meta.json` — probe result, env, cold engine init, `/dev/shm` delta,
  residual `.t3fs.tmp.*` audit (non-zero residuals make the benchmark exit 1).

## Offline assets

```bash
# Refresh wheelhouse + generic apt repo (no kernel headers):
scripts/prepare_offline_assets.sh

# Also fetch linux-headers for a specific kernel (as run_t_m3_aliyun.sh does):
scripts/prepare_offline_assets.sh --kernel-version 6.8.0-163-generic
```

Artifacts land in `bench-offline/` (`wheels/`, `wheels.tar`, `apt/generic/`,
`apt/headers-<kver>/`, `apt-repo-<kver>.tar`). Pass `--force` to re-download.
