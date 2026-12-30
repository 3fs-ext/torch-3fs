#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# T-M3 one-command Aliyun orchestration for torch-3fs (3FS vnext + Ubuntu 24.04).
#
# Lifecycle (preflight/provision/destroy/watchdog/drop_caches) is delegated to
# lance-3fs bench_3fs_cluster.sh; 3FS deployment is delegated to the vnext
# offline bundle bootstrap_vnext_cluster.sh. The old 3fs_offline_bundle
# (main branch) restore path is intentionally NOT used.
set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DRY_RUN=0
MOCK_LOCAL=0
KEEP=0
CONFIG_FILE=""
CLI_RUN_ID=""
LANCE_3FS_DIR="${REPO_ROOT}/../lance-3fs"
VNEXT_BUNDLE_DIR="${REPO_ROOT}/../3fs_offline_bundle_vnext"

log() { printf '[run_t_m3 %s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

usage() {
    cat <<'USAGE'
Usage: scripts/run_t_m3_aliyun.sh [options]

Options:
  --mock-local                 Run bench_torch_3fs.py --mock-local locally (no cloud)
  --dry-run                    Print planned commands without executing
  --config <env_file>          KEY=VALUE config file (same format as bench_3fs_cluster.env)
  --run-id <id>                Run id (default: run-YYYYMMDD-HHMMSS)
  --keep                       Keep the created cluster and remote files (skip destroy)
  --lance-3fs-dir <path>       lance-3fs repo (default: ../lance-format/lance-3fs)
  --vnext-bundle-dir <path>    3FS vnext offline bundle (default: ../lance-format/3fs_offline_bundle_vnext)
  -h, --help                   Show this help

Config/env keys (environment overrides config file):
  CLUSTER_MODE=attach|deploy|create
                               attach=existing vnext cluster; deploy=existing fresh Ubuntu24 hosts
                               (offline install vnext, no lifecycle); create=rent spot then destroy on exit
  IMAGE_ID                     Ubuntu 24.04 image id (required for create)
  SSH_KEY, SSH_USER, CLIENT_PUBLIC_IP, CLIENT_PRIVATE_IP,
  STORAGE_PRIVATE_IPS, META_PRIVATE_IP
  DATA_DISK_IOPS, DATA_DISK_EXTRA_ARGS, MAX_CLUSTER_MINUTES
  FORMAT_DATA_DISKS, BUILD_ERDMA, UPLOAD_BUNDLE
  PAYLOAD_MIB, DCP_PER_RANK_MIB, DCP_RANKS, REPS, SKIP_ABLATION, EXTRA_1REP_DIR
  PYTHON_BIN, WHEEL_PATH, REMOTE_LIB_PATH
USAGE
}

load_config_file() {
    local file="$1"
    [[ -f "$file" ]] || die "config file not found: $file"
    local line key val
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*$ ]] && continue
        [[ "$line" =~ ^[[:space:]]*# ]] && continue
        [[ "$line" == *=* ]] || die "invalid config line (expected KEY=VALUE): $line"
        key="${line%%=*}"
        val="${line#*=}"
        key="$(printf '%s' "$key" | tr -d '[:space:]')"
        [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "invalid config key: $key"
        if [[ "$val" =~ ^\"(.*)\"$ ]]; then
            val="${BASH_REMATCH[1]}"
        elif [[ "$val" =~ ^\'(.*)\'$ ]]; then
            val="${BASH_REMATCH[1]}"
        else
            val="${val%%[[:space:]]#*}"
            val="${val%"${val##*[![:space:]]}"}"
        fi
        if [[ -z "${!key+x}" ]]; then
            printf -v "$key" '%s' "$val"
            export "$key"
        fi
    done < "$file"
}

# Pre-scan --config so config values load before defaults.
_seen_config=0
for _arg in "$@"; do
    if [[ $_seen_config == 1 ]]; then
        CONFIG_FILE="$_arg"
        _seen_config=0
        continue
    fi
    if [[ "$_arg" == "--config" ]]; then
        _seen_config=1
        continue
    fi
    if [[ "$_arg" == --config=* ]]; then
        CONFIG_FILE="${_arg#--config=}"
        continue
    fi
done
unset _seen_config _arg

if [[ -n "$CONFIG_FILE" ]]; then
    load_config_file "$CONFIG_FILE"
fi

# Defaults (environment/config values win).
: "${CLUSTER_MODE:=attach}"
: "${LOCAL_RESULTS_DIR:=$REPO_ROOT/bench-results}"
: "${CLUSTER_ARTIFACT_DIR:=$LANCE_3FS_DIR/bench-results/bench_3fs_cluster}"
: "${SSH_USER:=root}"
: "${SSH_KEY:=}"
: "${CLIENT_PUBLIC_IP:=}"
: "${CLIENT_PRIVATE_IP:=10.0.1.5}"
: "${STORAGE_PRIVATE_IPS:=10.0.1.1,10.0.1.2,10.0.1.3}"
: "${META_PRIVATE_IP:=10.0.1.4}"
: "${IMAGE_ID:=}"
: "${DATA_DISK_IOPS:=30000}"
: "${DATA_DISK_EXTRA_ARGS:=}"
: "${DATA_DISK_DEVICE:=/dev/xvdb}"
: "${MAX_CLUSTER_MINUTES:=120}"
: "${FORMAT_DATA_DISKS:=1}"
: "${BUILD_ERDMA:=1}"
: "${UPLOAD_BUNDLE:=1}"
: "${REMOTE_WORK_DIR:=/data/bench}"
: "${REMOTE_BENCH_DIR:=$REMOTE_WORK_DIR/torch-3fs}"
: "${REMOTE_VENV:=$REMOTE_WORK_DIR/.venv-torch3fs}"
: "${REMOTE_OUT_ROOT:=/data/results/torch_3fs_tm3}"
: "${REMOTE_3FS_MOUNT:=/mnt/3fs}"
: "${REMOTE_LIB_PATH:=/opt/3fs/lib/libhf3fs_api_shared.so}"
: "${OFFLINE_ASSETS_DIR:=$REPO_ROOT/bench-offline}"
: "${OFFLINE_PREPARE_SCRIPT:=$SCRIPT_DIR/prepare_offline_assets.sh}"
: "${FUSE_DAEMON_NAME:=hf3fs_fuse_main}"
: "${PAYLOAD_MIB:=}"
: "${DCP_PER_RANK_MIB:=}"
: "${DCP_RANKS:=}"
: "${REPS:=}"
: "${SKIP_ABLATION:=0}"
: "${EXTRA_1REP_DIR:=}"
: "${PYTHON_BIN:=}"
: "${WHEEL_PATH:=}"
: "${TORCH_VERSION:=2.9.1}"
: "${SAFETENSORS_VERSION:=0.8.0}"
: "${NUMPY_VERSION:=2.6.0}"

# CLI overrides
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --mock-local) MOCK_LOCAL=1; shift ;;
        --keep) KEEP=1; shift ;;
        --config)
            [[ $# -ge 2 ]] || die "--config requires a file argument"
            CONFIG_FILE="$2"; shift 2 ;;
        --config=*) CONFIG_FILE="${1#--config=}"; shift ;;
        --run-id)
            [[ $# -ge 2 ]] || die "--run-id requires a value"
            CLI_RUN_ID="$2"; shift 2 ;;
        --run-id=*) CLI_RUN_ID="${1#--run-id=}"; shift ;;
        --lance-3fs-dir)
            [[ $# -ge 2 ]] || die "--lance-3fs-dir requires a value"
            LANCE_3FS_DIR="$2"; shift 2 ;;
        --lance-3fs-dir=*) LANCE_3FS_DIR="${1#--lance-3fs-dir=}"; shift ;;
        --vnext-bundle-dir)
            [[ $# -ge 2 ]] || die "--vnext-bundle-dir requires a value"
            VNEXT_BUNDLE_DIR="$2"; shift 2 ;;
        --vnext-bundle-dir=*) VNEXT_BUNDLE_DIR="${1#--vnext-bundle-dir=}"; shift ;;
        -*) die "unknown option: $1 (try --help)" ;;
        *) die "unexpected positional argument: $1" ;;
    esac
done

RUN_ID="${CLI_RUN_ID:-run-$(date -u +%Y%m%d-%H%M%S)}"
RUN_ID="${RUN_ID//[^A-Za-z0-9._-]/-}"
LANCE_3FS_DIR="$(cd "$LANCE_3FS_DIR" 2>/dev/null && pwd || true)"
[[ -n "$LANCE_3FS_DIR" ]] || LANCE_3FS_DIR="${REPO_ROOT}/../lance-3fs"
CLUSTER_SCRIPT="$LANCE_3FS_DIR/scripts/bench_3fs_cluster.sh"
VNEXT_BOOTSTRAP="$VNEXT_BUNDLE_DIR/scripts/bootstrap_vnext_cluster.sh"
LOCAL_RUN_DIR="$LOCAL_RESULTS_DIR/$RUN_ID"
REMOTE_OUT_DIR="$REMOTE_OUT_ROOT/$RUN_ID"

CLUSTER_CREATED=0
KEY_STAGED=0

run_cmd() {
    log "+ $*"
    if [[ $DRY_RUN == 1 ]]; then
        return 0
    fi
    "$@"
}

# ---------------------------------------------------------------------------
# Mock-local mode (zero cloud cost)
# ---------------------------------------------------------------------------
if [[ $MOCK_LOCAL == 1 ]]; then
    if [[ -n "$PYTHON_BIN" ]]; then
        PY="$PYTHON_BIN"
    elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        PY="$REPO_ROOT/.venv/bin/python"
    else
        PY="python3"
    fi
    MOCK_OUT="${MOCK_OUT:-$LOCAL_RUN_DIR/mock-local}"
    log "mock-local: $PY $SCRIPT_DIR/bench_torch_3fs.py --mock-local --out-dir $MOCK_OUT"
    if [[ $DRY_RUN == 1 ]]; then
        exit 0
    fi
    "$PY" "$SCRIPT_DIR/bench_torch_3fs.py" --mock-local --out-dir "$MOCK_OUT"
    log "mock-local results: $MOCK_OUT"
    exit 0
fi

# ---------------------------------------------------------------------------
# Local prebuild
# ---------------------------------------------------------------------------
build_wheel() {
    if [[ -n "$WHEEL_PATH" ]]; then
        [[ $DRY_RUN == 1 || -f "$WHEEL_PATH" ]] || die "WHEEL_PATH not found: $WHEEL_PATH"
        log "using prebuilt wheel: $WHEEL_PATH"
        return 0
    fi
    local maturin_bin="maturin"
    if [[ -x "$REPO_ROOT/.venv/bin/maturin" ]]; then
        maturin_bin="$REPO_ROOT/.venv/bin/maturin"
    fi
    log "+ (cd $REPO_ROOT && $maturin_bin build --release)"
    if [[ $DRY_RUN == 1 ]]; then
        WHEEL_PATH="$(ls -1t "$REPO_ROOT"/target/wheels/torch_3fs-*-cp311-abi3-*.whl 2>/dev/null | head -n1 || true)"
        [[ -n "$WHEEL_PATH" ]] || WHEEL_PATH="$REPO_ROOT/target/wheels/torch_3fs-0.1.0-cp311-abi3-manylinux_2_34_x86_64.whl"
        return 0
    fi
    (cd "$REPO_ROOT" && "$maturin_bin" build --release)
    WHEEL_PATH="$(ls -1t "$REPO_ROOT"/target/wheels/torch_3fs-*-cp311-abi3-*.whl 2>/dev/null | head -n1 || true)"
    [[ -n "$WHEEL_PATH" && -f "$WHEEL_PATH" ]] || die "maturin build did not produce a cp311-abi3 wheel"
    log "built wheel: $WHEEL_PATH"
}

# ---------------------------------------------------------------------------
# SSH helpers (client public IP is the jump host for private nodes)
# ---------------------------------------------------------------------------
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30)

require_ssh_config() {
    [[ -n "$SSH_KEY" ]] || die "SSH_KEY is required"
    [[ -f "$SSH_KEY" ]] || die "SSH_KEY not found: $SSH_KEY"
    [[ -n "$CLIENT_PUBLIC_IP" ]] || die "CLIENT_PUBLIC_IP is required"
}

ssh_client() {
    local cmd="$1"
    if [[ $DRY_RUN == 1 ]]; then
        log "[dry-run] ssh client ($CLIENT_PUBLIC_IP): $cmd"
        return 0
    fi
    ssh -i "$SSH_KEY" "${SSH_OPTS[@]}" "${SSH_USER}@${CLIENT_PUBLIC_IP}" "$cmd"
}

ssh_node() {
    local host="$1" cmd="$2"
    if [[ $DRY_RUN == 1 ]]; then
        log "[dry-run] ssh $host: $cmd"
        return 0
    fi
    ssh -i "$SSH_KEY" "${SSH_OPTS[@]}" \
        -o "ProxyCommand=ssh -i '$SSH_KEY' -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -W %h:%p ${SSH_USER}@${CLIENT_PUBLIC_IP}" \
        "${SSH_USER}@${host}" "$cmd"
}

scp_client() {
    local src="$1" dst="$2"
    if [[ $DRY_RUN == 1 ]]; then
        log "[dry-run] scp $src -> client:$dst"
        return 0
    fi
    scp -i "$SSH_KEY" "${SSH_OPTS[@]}" -q "$src" "${SSH_USER}@${CLIENT_PUBLIC_IP}:$dst"
}

scp_node() {
    local host="$1" src="$2" dst="$3"
    if [[ $DRY_RUN == 1 ]]; then
        log "[dry-run] scp $src -> $host:$dst"
        return 0
    fi
    scp -i "$SSH_KEY" "${SSH_OPTS[@]}" \
        -o "ProxyCommand=ssh -i '$SSH_KEY' -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -W %h:%p ${SSH_USER}@${CLIENT_PUBLIC_IP}" \
        -q "$src" "${SSH_USER}@${host}:$dst"
}

# ---------------------------------------------------------------------------
# Offline assets (cloud nodes have no outbound internet)
# ---------------------------------------------------------------------------
wait_ssh_client() {
    local i
    for i in $(seq 1 40); do
        if ssh_client "true" >/dev/null 2>&1; then return 0; fi
        sleep 3
    done
    die "timed out waiting for SSH on client $CLIENT_PUBLIC_IP"
}

wait_ssh_node() {
    local host="$1" i
    for i in $(seq 1 40); do
        if ssh_node "$host" "true" >/dev/null 2>&1; then return 0; fi
        sleep 3
    done
    die "timed out waiting for SSH on node $host"
}

get_cluster_kernel() {
    local kver ip k
    kver="$(ssh_client "uname -r" | tr -d '\r\n')"
    [[ -n "$kver" ]] || die "could not read kernel version from client"
    IFS=',' read -r -a _sips <<< "$STORAGE_PRIVATE_IPS"
    for ip in "${_sips[@]}" "$META_PRIVATE_IP"; do
        k="$(ssh_node "$ip" "uname -r" | tr -d '\r\n')"
        [[ "$k" == "$kver" ]] || die "kernel version mismatch: client=$kver node($ip)=$k"
    done
    printf '%s' "$kver"
}

prepare_offline_assets() {
    local kver="${1:-}"
    local pargs=(--assets-dir "$OFFLINE_ASSETS_DIR")
    [[ -n "$kver" ]] && pargs+=(--kernel-version "$kver")
    log "preparing offline assets locally: $OFFLINE_PREPARE_SCRIPT ${pargs[*]}"
    bash "$OFFLINE_PREPARE_SCRIPT" "${pargs[@]}"
}

APT_PRESTAGE_SCRIPT='set -euo pipefail
mkdir -p /data/offline/apt
if [ -f /data/offline/apt/.prestaged ]; then echo OFFLINE_APT_SKIP; exit 0; fi
tar -xf /data/offline/apt-repo.tar -C /data/offline/apt
rm -f /data/offline/apt-repo.tar
mkdir -p /etc/apt/backup-tm3
shopt -s nullglob
for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.sources /etc/apt/sources.list.d/*.list; do
  [[ "$f" == "/etc/apt/sources.list.d/tm3-offline.list" ]] && continue
  mv "$f" /etc/apt/backup-tm3/ 2>/dev/null || true
done
printf "deb [trusted=yes] file:/data/offline/apt ./\n" > /etc/apt/sources.list.d/tm3-offline.list
if dpkg-query -W -f="\${Status}\n" erdma 2>/dev/null | grep -Eq "^(install|hold)"; then
  DEBIAN_FRONTEND=noninteractive dpkg --purge --force-all erdma >/dev/null 2>&1 || true
fi
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $(cat /data/offline/apt/packages.list)
touch /data/offline/apt/.prestaged
echo OFFLINE_APT_OK'

prestage_apt_client() {
    local tar="$1"
    ssh_client "mkdir -p /data/offline"
    if ssh_client "test -f /data/offline/apt/.prestaged" >/dev/null 2>&1; then
        log "client already prestaged (offline apt marker present); skipping"
        return 0
    fi
    scp_client "$tar" "/data/offline/apt-repo.tar"
    ssh_client "$APT_PRESTAGE_SCRIPT"
}

prestage_apt_node() {
    local ip="$1" tar="$2"
    ssh_node "$ip" "mkdir -p /data/offline"
    if ssh_node "$ip" "test -f /data/offline/apt/.prestaged" >/dev/null 2>&1; then
        log "$ip already prestaged (offline apt marker present); skipping"
        return 0
    fi
    scp_node "$ip" "$tar" "/data/offline/apt-repo.tar"
    ssh_node "$ip" "$APT_PRESTAGE_SCRIPT"
}

has_build_prereqs_on_all() {
    # dkms/gcc/make come from the offline generic apt repo; only the kernel
    # build tree (linux-headers-<kver>) needs a kernel-version-specific download.
    local cmd='test -d /lib/modules/$(uname -r)/build'
    ssh_client "$cmd" >/dev/null 2>&1 || return 1
    IFS=',' read -r -a _sips <<< "$STORAGE_PRIVATE_IPS"
    local ip
    for ip in "${_sips[@]}" "$META_PRIVATE_IP"; do
        ssh_node "$ip" "$cmd" >/dev/null 2>&1 || return 1
    done
    return 0
}

# Data disk = a whole disk of the expected size whose mountpoints (if any) are
# only under /storage (blank disk, or already formatted/mounted /storage/data1
# or /storage/fdb from a previous attempt). System disks have / or /boot mounts.
_LIST_BLANK_DISKS_REMOTE='for d in $(lsblk -dpno NAME); do size=$(lsblk -dpno SIZE "$d" | tr -d " "); bad=0; for mp in $(lsblk -no MOUNTPOINT "$d"); do case "$mp" in /storage/*) ;; *) bad=1;; esac; done; [ $bad -eq 0 ] && echo "$d $size"; done'

_pick_blank_disk() {
    local host="$1" want="$2" out="$3"
    local picks=() dev size
    while IFS=' ' read -r dev size; do
        [[ -n "$dev" ]] || continue
        [[ "$size" == "$want" ]] && picks+=("$dev")
    done <<< "$out"
    if [[ ${#picks[@]} -ne 1 ]]; then
        die "expected exactly one blank ${want} data disk on $host; candidates: ${out:-none}"
    fi
    printf '%s' "${picks[0]}"
}

detect_blank_disk_client() {
    local want="$1" out
    out="$(ssh_client "$_LIST_BLANK_DISKS_REMOTE")"
    _pick_blank_disk "client(${CLIENT_PUBLIC_IP})" "$want" "$out"
}

detect_blank_disk_node() {
    local host="$1" want="$2" out
    out="$(ssh_node "$host" "$_LIST_BLANK_DISKS_REMOTE")"
    _pick_blank_disk "$host" "$want" "$out"
}

find_cached_erdma() {
    local kver="$1"
    local dir="$OFFLINE_ASSETS_DIR/erdma/$kver"
    local f vermagic
    for f in "$dir"/erdma.ko "$dir"/erdma.ko.zst "$dir"/erdma.ko.xz; do
        [[ -f "$f" ]] || continue
        if command -v modinfo >/dev/null 2>&1; then
            vermagic="$(modinfo -F vermagic "$f" 2>/dev/null || true)"
            if [[ -n "$vermagic" && "$vermagic" != *"$kver"* ]]; then
                log "WARN: cached eRDMA module $f vermagic ($vermagic) does not match $kver; ignoring"
                continue
            fi
        fi
        printf '%s' "$f"
        return 0
    done
    return 1
}

push_cached_erdma_client() {
    local mod="$1" kver="$2" name
    name="$(basename "$mod")"
    ssh_client "mkdir -p /data/offline/erdma '/lib/modules/$kver/updates/tm3-erdma'"
    scp_client "$mod" "/data/offline/erdma/$name"
    ssh_client "set -e; cp -f '/data/offline/erdma/$name' '/lib/modules/$kver/updates/tm3-erdma/$name'; depmod -a '$kver'; echo erdma > /etc/modules-load.d/tm3-erdma.conf; rmmod erdma 2>/dev/null || true; modprobe erdma; sleep 1; test \"\$(cat /sys/module/erdma/parameters/compat_mode 2>/dev/null)\" = Y; echo ERDMA_CACHED_OK"
}

push_cached_erdma_node() {
    local host="$1" mod="$2" kver="$3" name
    name="$(basename "$mod")"
    ssh_node "$host" "mkdir -p /data/offline/erdma '/lib/modules/$kver/updates/tm3-erdma'"
    scp_node "$host" "$mod" "/data/offline/erdma/$name"
    ssh_node "$host" "set -e; cp -f '/data/offline/erdma/$name' '/lib/modules/$kver/updates/tm3-erdma/$name'; depmod -a '$kver'; echo erdma > /etc/modules-load.d/tm3-erdma.conf; rmmod erdma 2>/dev/null || true; modprobe erdma; sleep 1; test \"\$(cat /sys/module/erdma/parameters/compat_mode 2>/dev/null)\" = Y; echo ERDMA_CACHED_OK"
}

cache_erdma_from_client() {
    local kver="$1" dest="$OFFLINE_ASSETS_DIR/erdma/$kver" remote_path name
    local tmpdest
    tmpdest="$(mktemp -d)"
    if ! ssh_client "modinfo -n erdma" > "$tmpdest/path" 2>/dev/null; then
        rm -rf "$tmpdest"; return 1
    fi
    remote_path="$(tr -d '\r\n' < "$tmpdest/path")"
    name="$(basename "$remote_path")"
    if [[ -z "$remote_path" || "$name" != erdma.ko* ]]; then
        rm -rf "$tmpdest"; return 1
    fi
    scp -i "$SSH_KEY" "${SSH_OPTS[@]}" -q "${SSH_USER}@${CLIENT_PUBLIC_IP}:$remote_path" "$tmpdest/$name" || { rm -rf "$tmpdest"; return 1; }
    mkdir -p "$dest"
    cp -f "$tmpdest/$name" "$dest/$name"
    ssh_client "modinfo erdma; echo ---; uname -r; cat /sys/module/erdma/parameters/compat_mode" > "$dest/modinfo.txt" 2>/dev/null || true
    rm -rf "$tmpdest"
    log "cached eRDMA module locally: $dest/$name"
}

require_erdma_on_all_nodes() {
    local cmd='ls /sys/class/infiniband/erdma_* >/dev/null 2>&1 && rdma link show 2>/dev/null | grep -Eq "ACTIVE.*netdev eth0"'
    local bad=()
    ssh_client "$cmd" >/dev/null 2>&1 || bad+=("client(${CLIENT_PUBLIC_IP})")
    IFS=',' read -r -a _sips <<< "$STORAGE_PRIVATE_IPS"
    local ip
    for ip in "${_sips[@]}" "$META_PRIVATE_IP"; do
        ssh_node "$ip" "$cmd" >/dev/null 2>&1 || bad+=("$ip")
    done
    if [[ ${#bad[@]} -gt 0 ]]; then
        die "preflight: eRDMA device not ready on: ${bad[*]}. Each node must expose /sys/class/infiniband/erdma_* and 'rdma link show' ACTIVE netdev eth0 (check the Aliyun eRDMA option at purchase time)."
    fi
    log "preflight: eRDMA device present and ACTIVE on eth0 for all 5 nodes"
}

upload_bundle_via_client() {
    local local_tar remote_tar="/tmp/3fs-bundle-vnext.tar.gz"
    local _storage_space _storage_ips
    local_tar="$(mktemp /tmp/3fs-bundle-vnext.XXXXXX.tar.gz)"
    log "packing $VNEXT_BUNDLE_DIR -> $local_tar"
    tar -czf "$local_tar" -C "$VNEXT_BUNDLE_DIR" .
    IFS=',' read -r -a _storage_ips <<< "$STORAGE_PRIVATE_IPS"
    _storage_space="$(printf '%s' "$STORAGE_PRIVATE_IPS" | tr ',' ' ')"

    log "staging SSH key on client for client->node VPC distribution"
    ssh_client "mkdir -p /data/offline '$REMOTE_BENCH_DIR'"
    scp_client "$SSH_KEY" "$REMOTE_BENCH_DIR/.tm3_ssh_key"
    ssh_client "chmod 600 '$REMOTE_BENCH_DIR/.tm3_ssh_key'"
    KEY_STAGED=1

    log "uploading bundle archive to client once ($(du -h "$local_tar" | cut -f1))"
    scp_client "$local_tar" "$remote_tar"
    rm -f "$local_tar"

    log "distributing bundle from client over VPC to: ${_storage_ips[*]} $META_PRIVATE_IP"
    ssh_client "set -e
        mkdir -p /data/3fs_bundle_vnext
        tar -xzf '$remote_tar' -C /data/3fs_bundle_vnext
        for ip in $_storage_space $META_PRIVATE_IP; do
            scp -i '$REMOTE_BENCH_DIR/.tm3_ssh_key' -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -q '$remote_tar' '${SSH_USER}'@\$ip:/tmp/3fs-bundle-vnext.tar.gz
            ssh -i '$REMOTE_BENCH_DIR/.tm3_ssh_key' -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null '${SSH_USER}'@\$ip 'mkdir -p /data/3fs_bundle_vnext && tar -xzf /tmp/3fs-bundle-vnext.tar.gz -C /data/3fs_bundle_vnext && rm -f /tmp/3fs-bundle-vnext.tar.gz'
        done
        rm -f '$remote_tar'"
}

deploy_vnext_offline() {
    require_erdma_on_all_nodes
    local kver_cache="" kver_apt="" apt_tar cached_mod=""
    kver_cache="$(get_cluster_kernel)"
    if [[ "$BUILD_ERDMA" == "1" ]]; then
        if cached_mod="$(find_cached_erdma "$kver_cache")"; then
            log "using cached eRDMA module for $kver_cache: $cached_mod (skip per-node DKMS compile)"
        elif has_build_prereqs_on_all; then
            log "no cached eRDMA module; all nodes already have kernel headers + build-essential + dkms; skipping linux-headers download"
        else
            kver_apt="$kver_cache"
            log "nodes missing build prerequisites; fetching linux-headers-$kver_apt locally"
        fi
    fi
    prepare_offline_assets "$kver_apt"
    apt_tar="$OFFLINE_ASSETS_DIR/apt-repo-${kver_apt:-generic}.tar"
    [[ -f "$apt_tar" ]] || die "apt repo tarball missing after prepare: $apt_tar"
    [[ -f "$OFFLINE_ASSETS_DIR/wheels.tar" ]] || die "wheels.tar missing after prepare"

    IFS=',' read -r -a _storage_ips <<< "$STORAGE_PRIVATE_IPS"
    [[ ${#_storage_ips[@]} -eq 3 ]] || die "STORAGE_PRIVATE_IPS must contain 3 IPs (storage1-3)"

    log "prestaging offline apt repo on client + storage1..3 + meta"
    prestage_apt_client "$apt_tar"
    local ip
    for ip in "${_storage_ips[@]}" "$META_PRIVATE_IP"; do
        prestage_apt_node "$ip" "$apt_tar"
    done

    local dev_client dev_s1 dev_s2 dev_s3 dev_meta
    dev_client="$(detect_blank_disk_client 200G)"
    dev_s1="$(detect_blank_disk_node "${_storage_ips[0]}" 500G)"
    dev_s2="$(detect_blank_disk_node "${_storage_ips[1]}" 500G)"
    dev_s3="$(detect_blank_disk_node "${_storage_ips[2]}" 500G)"
    dev_meta="$(detect_blank_disk_node "$META_PRIVATE_IP" 500G)"
    log "detected data disks: client=$dev_client storage1=$dev_s1 storage2=$dev_s2 storage3=$dev_s3 meta=$dev_meta"

    _vn_bootstrap() {
        CLIENT_PUBLIC_IP="$CLIENT_PUBLIC_IP" \
        CLIENT_PRIVATE_IP="$CLIENT_PRIVATE_IP" \
        STORAGE_PRIVATE_IPS="$STORAGE_PRIVATE_IPS" \
        META_PRIVATE_IP="$META_PRIVATE_IP" \
        SSH_KEY="$SSH_KEY" SSH_USER="$SSH_USER" \
        PREFIX="/opt/3fs" \
        bash "$VNEXT_BOOTSTRAP" "$@"
    }

    if [[ "$UPLOAD_BUNDLE" == "1" ]]; then
        upload_bundle_via_client
    else
        log "UPLOAD_BUNDLE=0; assuming /data/3fs_bundle_vnext already present on all nodes"
    fi

    local remote_bundle="/data/3fs_bundle_vnext"
    local node_build_erdma="$BUILD_ERDMA"
    if [[ -n "$cached_mod" ]]; then
        node_build_erdma=0
    fi
    log "installing vnext runtime/configs per node (DATA_DISK_DEVICE detected per node, node BUILD_ERDMA=$node_build_erdma)"
    ssh_client "env FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$node_build_erdma PREFIX=/opt/3fs DATA_DISK_DEVICE=$dev_client bash '$remote_bundle/scripts/install_node.sh' client"
    ssh_node "${_storage_ips[0]}" "env FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$node_build_erdma PREFIX=/opt/3fs DATA_DISK_DEVICE=$dev_s1 bash '$remote_bundle/scripts/install_node.sh' storage1"
    ssh_node "${_storage_ips[1]}" "env FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$node_build_erdma PREFIX=/opt/3fs DATA_DISK_DEVICE=$dev_s2 bash '$remote_bundle/scripts/install_node.sh' storage2"
    ssh_node "${_storage_ips[2]}" "env FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$node_build_erdma PREFIX=/opt/3fs DATA_DISK_DEVICE=$dev_s3 bash '$remote_bundle/scripts/install_node.sh' storage3"
    ssh_node "$META_PRIVATE_IP" "env FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$node_build_erdma PREFIX=/opt/3fs DATA_DISK_DEVICE=$dev_meta bash '$remote_bundle/scripts/install_node.sh' meta"

    if [[ -n "$cached_mod" ]]; then
        log "pushing cached eRDMA module ($(basename "$cached_mod")) to all 5 nodes"
        push_cached_erdma_client "$cached_mod" "$kver_cache"
        for ip in "${_storage_ips[@]}" "$META_PRIVATE_IP"; do
            push_cached_erdma_node "$ip" "$cached_mod" "$kver_cache"
        done
    elif [[ "$BUILD_ERDMA" == "1" ]]; then
        log "caching compiled eRDMA module from client for future runs (kver=$kver_cache)"
        cache_erdma_from_client "$kver_cache" || log "WARN: could not cache eRDMA module from client"
    fi

    log "bootstrapping meta/cluster/finalize/client"
    _vn_bootstrap bootstrap-meta
    _vn_bootstrap start-data
    _vn_bootstrap finalize
    _vn_bootstrap client
}

# ---------------------------------------------------------------------------
# G0 gate (Ubuntu 24.04 + 3FS vnext readiness)
# ---------------------------------------------------------------------------
g0_gate() {
    log "G0 gate: verifying Ubuntu 24.04 + 3FS vnext readiness on 5 nodes"
    local nodes=("$CLIENT_PRIVATE_IP" "$META_PRIVATE_IP")
    local ip
    IFS=',' read -r -a _storage_ips <<< "$STORAGE_PRIVATE_IPS"
    nodes+=("${_storage_ips[@]}")

    ssh_client "set -e
        . /etc/os-release; [ \"\$VERSION_ID\" = '24.04' ] || { echo \"client os=\$VERSION_ID, need 24.04\"; exit 1; }
        cat /sys/module/erdma/parameters/compat_mode | grep -qx Y
        rdma link show | grep -Eq 'ACTIVE.*netdev eth0'
        systemctl is-active fuse_main.service
        mountpoint -q '$REMOTE_3FS_MOUNT'
        test -f '$REMOTE_LIB_PATH'
        /opt/3fs/bin/hf3fs_fuse_main --version >/dev/null 2>&1 || true
        echo G0_CLIENT_OK"

    for ip in "${_storage_ips[@]}"; do
        ssh_node "$ip" "set -e
            . /etc/os-release; [ \"\$VERSION_ID\" = '24.04' ] || { echo \"$ip os=\$VERSION_ID, need 24.04\"; exit 1; }
            cat /sys/module/erdma/parameters/compat_mode | grep -qx Y
            rdma link show | grep -Eq 'ACTIVE.*netdev eth0'
            systemctl is-active storage_main
            echo G0_STORAGE_OK"
    done
    ssh_node "$META_PRIVATE_IP" "set -e
        . /etc/os-release; [ \"\$VERSION_ID\" = '24.04' ] || { echo \"meta os=\$VERSION_ID, need 24.04\"; exit 1; }
        cat /sys/module/erdma/parameters/compat_mode | grep -qx Y
        rdma link show | grep -Eq 'ACTIVE.*netdev eth0'
        systemctl is-active foundationdb mgmtd_main meta_main
        dpkg-query -W -f='\${Version}' foundationdb-server | grep -q '^7\\.1\\.11'
        echo G0_META_OK"
}

# ---------------------------------------------------------------------------
# Cleanup trap
# ---------------------------------------------------------------------------
cleanup_staged_key() {
    if [[ $KEY_STAGED == 1 && $DRY_RUN == 0 ]]; then
        ssh -i "$SSH_KEY" "${SSH_OPTS[@]}" "${SSH_USER}@${CLIENT_PUBLIC_IP}" \
            "rm -f '$REMOTE_BENCH_DIR/.tm3_ssh_key' '$REMOTE_BENCH_DIR/drop_caches.sh'" >/dev/null 2>&1 || true
        KEY_STAGED=0
    fi
}

cleanup_on_exit() {
    local rc=$?
    trap - EXIT INT TERM
    cleanup_staged_key || true
    if [[ $CLUSTER_CREATED == 1 && $KEEP != 1 && $DRY_RUN == 0 ]]; then
        log "cleanup: destroying cluster for run $RUN_ID"
        local cargs=()
        [[ -n "$CONFIG_FILE" ]] && cargs+=(--config "$CONFIG_FILE")
        cargs+=(--run-id "$RUN_ID")
        "$CLUSTER_SCRIPT" "${cargs[@]}" destroy \
            || log "WARN: destroy failed; destroy manually: $CLUSTER_SCRIPT --run-id $RUN_ID destroy"
    fi
    exit "$rc"
}

# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
if [[ $DRY_RUN == 1 ]]; then
    log "[dry-run] prebuild wheel"
    build_wheel

    if [[ "$CLUSTER_MODE" == "create" ]]; then
        [[ -n "$IMAGE_ID" ]] || log "[dry-run] NOTE: IMAGE_ID is empty; real create requires an Ubuntu 24.04 image id"
        log "[dry-run] lifecycle via $CLUSTER_SCRIPT (create; Ubuntu 24.04 IMAGE_ID required)"
        export CLUSTER_MODE IMAGE_ID DATA_DISK_IOPS DATA_DISK_EXTRA_ARGS DATA_DISK_DEVICE MAX_CLUSTER_MINUTES
        cargs=()
        [[ -n "$CONFIG_FILE" ]] && cargs+=(--config "$CONFIG_FILE")
        cargs+=(--run-id "$RUN_ID")
        run_cmd "$CLUSTER_SCRIPT" "${cargs[@]}" preflight
        run_cmd "$CLUSTER_SCRIPT" "${cargs[@]}" provision
        log "[dry-run] register EXIT/INT/TERM trap -> $CLUSTER_SCRIPT --run-id $RUN_ID destroy (unless --keep)"
    fi
    if [[ "$CLUSTER_MODE" == "create" || "$CLUSTER_MODE" == "deploy" ]]; then
        log "[dry-run] ($CLUSTER_MODE) wait SSH -> preflight eRDMA (/sys/class/infiniband/erdma_* + rdma link ACTIVE netdev eth0 on all 5 nodes)"
        log "[dry-run] if $OFFLINE_ASSETS_DIR/erdma/<kver>/erdma.ko* exists: node BUILD_ERDMA=0 + push cached module; else DKMS build once and cache to local"
        log "[dry-run] prepare local offline assets (wheels + apt repo)"
        log "[dry-run] prestage offline apt repo to client + storage1..3 + meta (backup remote apt sources, local file repo, apt-get install packages.list)"
        log "[dry-run] detect blank data disks per node by size (client 200G, storage/meta 500G)"
        log "[dry-run] upload vnext bundle once to client, then client distributes over VPC to storage1..3 + meta; install_node.sh per node with detected DATA_DISK_DEVICE; bootstrap-meta/start-data/finalize/client (FORMAT_DATA_DISKS=$FORMAT_DATA_DISKS BUILD_ERDMA=$BUILD_ERDMA)"
    else
        log "[dry-run] CLUSTER_MODE=attach: skip provision/destroy; require existing Ubuntu 24.04 + vnext cluster"
        log "[dry-run] offline assets locally: $OFFLINE_PREPARE_SCRIPT --assets-dir $OFFLINE_ASSETS_DIR (wheels.tar + apt-repo-generic.tar); prestage client apt repo only if python3-venv is missing"
    fi
    g0_gate
    log "[dry-run] upload wheels.tar -> client:/data/offline (extract to /data/offline/wheels)"
    log "[dry-run] stage SSH key + drop_caches wrapper to client:$REMOTE_BENCH_DIR"
    log "[dry-run] upload $WHEEL_PATH and $SCRIPT_DIR/bench_torch_3fs.py to client:$REMOTE_BENCH_DIR"
    log "[dry-run] remote venv $REMOTE_VENV OFFLINE: pip install --no-index --find-links /data/offline/wheels torch==$TORCH_VERSION safetensors==$SAFETENSORS_VERSION numpy==${NUMPY_VERSION:-2.6.0}; then wheel"
    log "[dry-run] run bench_torch_3fs.py --real-3fs --bench-dir $REMOTE_3FS_MOUNT/bench_torch --out-dir $REMOTE_OUT_DIR --drop-caches-cmd $REMOTE_BENCH_DIR/drop_caches.sh"
    log "[dry-run] pull $REMOTE_OUT_DIR -> $LOCAL_RUN_DIR/"
    log "[dry-run] complete"
    exit 0
fi

[[ "$CLUSTER_MODE" == "attach" || "$CLUSTER_MODE" == "deploy" || "$CLUSTER_MODE" == "create" ]] || die "CLUSTER_MODE must be attach, deploy or create"
if [[ "$CLUSTER_MODE" == "create" ]]; then
    [[ -f "$CLUSTER_SCRIPT" ]] || die "lance-3fs cluster script not found: $CLUSTER_SCRIPT"
    [[ -n "$IMAGE_ID" ]] || die "CLUSTER_MODE=create requires IMAGE_ID pointing to an Ubuntu 24.04 image"
fi
if [[ "$CLUSTER_MODE" == "create" || "$CLUSTER_MODE" == "deploy" ]]; then
    [[ -f "$VNEXT_BOOTSTRAP" ]] || die "vnext bootstrap script not found: $VNEXT_BOOTSTRAP"
    [[ -f "$OFFLINE_PREPARE_SCRIPT" ]] || die "offline prepare script not found: $OFFLINE_PREPARE_SCRIPT"
fi
if [[ "$CLUSTER_MODE" == "attach" || "$CLUSTER_MODE" == "deploy" ]]; then
    [[ -n "$CLIENT_PUBLIC_IP" && -n "$SSH_KEY" ]] || die "$CLUSTER_MODE mode requires CLIENT_PUBLIC_IP and SSH_KEY"
fi

build_wheel

if [[ "$CLUSTER_MODE" == "create" ]]; then
    export CLUSTER_MODE IMAGE_ID DATA_DISK_IOPS DATA_DISK_EXTRA_ARGS DATA_DISK_DEVICE MAX_CLUSTER_MINUTES
    cargs=()
    [[ -n "$CONFIG_FILE" ]] && cargs+=(--config "$CONFIG_FILE")
    cargs+=(--run-id "$RUN_ID")
    log "lifecycle: preflight + provision via $CLUSTER_SCRIPT"
    "$CLUSTER_SCRIPT" "${cargs[@]}" preflight
    "$CLUSTER_SCRIPT" "${cargs[@]}" provision
    CLUSTER_CREATED=1
    trap cleanup_on_exit EXIT INT TERM

    STATE_FILE="$CLUSTER_ARTIFACT_DIR/$RUN_ID/state.env"
    if [[ -f "$STATE_FILE" ]]; then
        while IFS='=' read -r k v; do
            case "$k" in
                CLIENT_PUBLIC_IP) CLIENT_PUBLIC_IP="${v:-$CLIENT_PUBLIC_IP}" ;;
                CLIENT_PRIVATE_IP) CLIENT_PRIVATE_IP="${v:-$CLIENT_PRIVATE_IP}" ;;
                STORAGE_PRIVATE_IPS) STORAGE_PRIVATE_IPS="${v:-$STORAGE_PRIVATE_IPS}" ;;
                META_PRIVATE_IP) META_PRIVATE_IP="${v:-$META_PRIVATE_IP}" ;;
            esac
        done < "$STATE_FILE"
    fi
    [[ -n "$SSH_KEY" && -f "$SSH_KEY" ]] || die "SSH_KEY missing after provision"
    [[ -n "$CLIENT_PUBLIC_IP" ]] || die "CLIENT_PUBLIC_IP missing after provision"

    wait_ssh_client
    IFS=',' read -r -a _storage_ips <<< "$STORAGE_PRIVATE_IPS"
    for _ip in "${_storage_ips[@]}" "$META_PRIVATE_IP"; do
        wait_ssh_node "$_ip"
    done
    deploy_vnext_offline
fi

if [[ "$CLUSTER_MODE" == "deploy" ]]; then
    trap cleanup_on_exit EXIT INT TERM
    wait_ssh_client
    IFS=',' read -r -a _storage_ips <<< "$STORAGE_PRIVATE_IPS"
    for _ip in "${_storage_ips[@]}" "$META_PRIVATE_IP"; do
        wait_ssh_node "$_ip"
    done
    deploy_vnext_offline
fi

if [[ "$CLUSTER_MODE" == "attach" ]]; then
    require_ssh_config
    wait_ssh_client
    prepare_offline_assets ""
    if ! ssh_client "python3 -m venv /tmp/.tm3_venv_probe >/dev/null 2>&1; rc=\$?; rm -rf /tmp/.tm3_venv_probe; exit \$rc"; then
        log "client python3-venv missing; prestaging generic offline apt repo on client"
        prestage_apt_client "$OFFLINE_ASSETS_DIR/apt-repo-generic.tar"
    fi
fi

g0_gate

# --- Deploy benchmark driver + python env on client ---
require_ssh_config
trap cleanup_on_exit EXIT INT TERM
ssh_client "mkdir -p '$REMOTE_BENCH_DIR' '$REMOTE_VENV' '$REMOTE_OUT_DIR' '$REMOTE_3FS_MOUNT/bench_torch'"

# Stage SSH key + drop_caches wrapper (client reaches storage/meta over VPC).
scp_client "$SSH_KEY" "$REMOTE_BENCH_DIR/.tm3_ssh_key"
ssh_client "chmod 600 '$REMOTE_BENCH_DIR/.tm3_ssh_key'"
KEY_STAGED=1

_storage_space="$(printf '%s' "$STORAGE_PRIVATE_IPS" | tr ',' ' ')"
DROP_TMP="$(mktemp)"
cat > "$DROP_TMP" <<EOF
#!/bin/bash
set -euo pipefail
sync; echo 3 > /proc/sys/vm/drop_caches
KEY='$REMOTE_BENCH_DIR/.tm3_ssh_key'
for ip in $_storage_space $META_PRIVATE_IP; do
  ssh -i "\$KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 '${SSH_USER}'@\$ip "sync; echo 3 > /proc/sys/vm/drop_caches"
done
EOF
scp_client "$DROP_TMP" "$REMOTE_BENCH_DIR/drop_caches.sh"
rm -f "$DROP_TMP"
ssh_client "chmod 700 '$REMOTE_BENCH_DIR/drop_caches.sh'"

scp_client "$SCRIPT_DIR/bench_torch_3fs.py" "$REMOTE_BENCH_DIR/bench_torch_3fs.py"
scp_client "$WHEEL_PATH" "$REMOTE_BENCH_DIR/$(basename "$WHEEL_PATH")"
WHEEL_REMOTE="$REMOTE_BENCH_DIR/$(basename "$WHEEL_PATH")"

log "uploading offline python wheelhouse to client"
ssh_client "mkdir -p /data/offline"
scp_client "$OFFLINE_ASSETS_DIR/wheels.tar" "/data/offline/wheels.tar"
ssh_client "set -e
    rm -rf /data/offline/wheels
    tar -xf /data/offline/wheels.tar -C /data/offline
    rm -f /data/offline/wheels.tar
    ls /data/offline/wheels | wc -l"

log "installing client python env OFFLINE in $REMOTE_VENV"
ssh_client "set -e
    python3 -m venv '$REMOTE_VENV'
    '$REMOTE_VENV/bin/pip' install --quiet --no-index --find-links /data/offline/wheels torch==$TORCH_VERSION safetensors==$SAFETENSORS_VERSION numpy==${NUMPY_VERSION:-2.6.0}
    '$REMOTE_VENV/bin/pip' install --quiet --no-index --find-links /data/offline/wheels '$WHEEL_REMOTE'
    '$REMOTE_VENV/bin/python' -c 'import torch, safetensors, torch_3fs; print(torch.__version__, safetensors.__version__)'"

BENCH_ARGS=(
    --real-3fs
    --bench-dir "$REMOTE_3FS_MOUNT/bench_torch"
    --out-dir "$REMOTE_OUT_DIR"
    --drop-caches-cmd "$REMOTE_BENCH_DIR/drop_caches.sh"
    --lib-path "$REMOTE_LIB_PATH"
    --fuse-daemon-name "$FUSE_DAEMON_NAME"
)
[[ -n "$PAYLOAD_MIB" ]] && BENCH_ARGS+=(--payload-mib "$PAYLOAD_MIB")
[[ -n "$DCP_PER_RANK_MIB" ]] && BENCH_ARGS+=(--dcp-per-rank-mib "$DCP_PER_RANK_MIB")
[[ -n "$DCP_RANKS" ]] && BENCH_ARGS+=(--dcp-ranks "$DCP_RANKS")
[[ -n "$REPS" ]] && BENCH_ARGS+=(--reps "$REPS")
[[ "$SKIP_ABLATION" == "1" ]] && BENCH_ARGS+=(--skip-ablation)
[[ -n "$EXTRA_1REP_DIR" ]] && BENCH_ARGS+=(--extra-1rep-dir "$EXTRA_1REP_DIR")

QUOTED_ARGS="$(printf '%q ' "${BENCH_ARGS[@]}")"
REMOTE_BENCH_CMD="export TORCH_3FS_FALLBACK_POSIX=0 TORCH_3FS_LIB_PATH='$REMOTE_LIB_PATH'; \
'$REMOTE_VENV/bin/python' '$REMOTE_BENCH_DIR/bench_torch_3fs.py' $QUOTED_ARGS"

log "running real-3fs benchmark on client"
if ! ssh_client "$REMOTE_BENCH_CMD"; then
    die "remote benchmark failed; artifacts (if any) remain in $REMOTE_OUT_DIR"
fi

# Pull results back (best effort even if benchmark failed above is skipped).
mkdir -p "$LOCAL_RESULTS_DIR"
scp -i "$SSH_KEY" "${SSH_OPTS[@]}" -q -r "${SSH_USER}@${CLIENT_PUBLIC_IP}:$REMOTE_OUT_DIR" "$LOCAL_RESULTS_DIR/"
log "results pulled to $LOCAL_RESULTS_DIR/$RUN_ID"
log "done"
