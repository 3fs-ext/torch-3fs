#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download/prepare offline assets for the T-M3 Aliyun run (Ubuntu 24.04 amd64).
#
# The cloud nodes have no outbound internet access, so everything needed on the
# nodes is prepared on this local machine and uploaded by run_t_m3_aliyun.sh:
#   - bench-offline/wheels/       cp312 x86_64 wheels (torch CPU, safetensors, torch_3fs, deps)
#   - bench-offline/wheels.tar    tarball of wheels/ for the client
#   - bench-offline/apt/generic/  debs for install_node.sh runtime + build-essential/dkms/python3-venv
#   - bench-offline/apt/headers-<KVER>/  debs for linux-headers-<KVER> (create mode, BUILD_ERDMA=1)
#   - bench-offline/apt-repo-<KVER>.tar  flat apt repo (Packages + Packages.gz + Release + packages.list)
#
# Usage:
#   scripts/prepare_offline_assets.sh [--assets-dir DIR] [--kernel-version KVER]
#                                     [--skip-wheels] [--skip-apt] [--force]
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ASSETS_DIR="${OFFLINE_ASSETS_DIR:-$REPO_ROOT/bench-offline}"
KERNEL_VERSION=""
SKIP_WHEELS=0
SKIP_APT=0
FORCE=0
TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
SAFETENSORS_VERSION="${SAFETENSORS_VERSION:-0.8.0}"
NUMPY_VERSION="${NUMPY_VERSION:-2.6.0}"

log() { printf '[offline %s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        --assets-dir) [[ $# -ge 2 ]] || die "--assets-dir requires a value"; ASSETS_DIR="$2"; shift 2 ;;
        --assets-dir=*) ASSETS_DIR="${1#--assets-dir=}"; shift ;;
        --kernel-version) [[ $# -ge 2 ]] || die "--kernel-version requires a value"; KERNEL_VERSION="$2"; shift 2 ;;
        --kernel-version=*) KERNEL_VERSION="${1#--kernel-version=}"; shift ;;
        --skip-wheels) SKIP_WHEELS=1; shift ;;
        --skip-apt) SKIP_APT=1; shift ;;
        --force) FORCE=1; shift ;;
        *) die "unknown argument: $1" ;;
    esac
done

GENERIC_PKGS=(
    ca-certificates curl xfsprogs util-linux iproute2 procps numactl
    fuse3 rdma-core ibverbs-providers ibverbs-utils libibverbs1 librdmacm1
    libnuma1 libdouble-conversion3 libevent-2.1-7t64 libdwarf1 libelf1t64
    libsodium23 libsnappy1v5 liblz4-1 liblzma5 libbz2-1.0 libzstd1 libssl3t64
    libpq5 libnl-3-200 libnl-route-3-200 libatomic1 libgoogle-perftools4t64
    zlib1g libgcc-s1 libstdc++6
    build-essential dkms python3-venv cmake
)

# ---------------------------------------------------------------------------
# Python wheelhouse
# ---------------------------------------------------------------------------
prepare_wheels() {
    local wheels_dir="$ASSETS_DIR/wheels"
    mkdir -p "$wheels_dir"
    local pip_bin=""
    if [[ -x "$REPO_ROOT/.venv/bin/pip" ]]; then
        pip_bin="$REPO_ROOT/.venv/bin/pip"
    elif command -v pip3 >/dev/null 2>&1; then
        pip_bin="pip3"
    else
        die "pip not found locally; create .venv or install pip3"
    fi
    if [[ $FORCE == 1 ]] || ! ls "$wheels_dir"/torch-"$TORCH_VERSION"*"cp312"*.whl >/dev/null 2>&1 \
        || ! ls "$wheels_dir"/safetensors-"$SAFETENSORS_VERSION"*.whl >/dev/null 2>&1 \
        || ! ls "$wheels_dir"/numpy-"$NUMPY_VERSION"*.whl >/dev/null 2>&1; then
        log "downloading python wheels (torch==$TORCH_VERSION CPU, safetensors==$SAFETENSORS_VERSION, cp312/x86_64)"
        "$pip_bin" download --dest "$wheels_dir" \
            --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple \
            --only-binary=:all: \
            --python-version 3.12 --implementation cp --abi cp312 \
            --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
            --platform manylinux2014_x86_64 --platform linux_x86_64 \
            "torch==$TORCH_VERSION" "safetensors==$SAFETENSORS_VERSION" "numpy==$NUMPY_VERSION"
    else
        log "python wheels already present in $wheels_dir"
    fi

    # Include the locally built torch-3fs wheel (if present).
    local t3fs_wheel
    t3fs_wheel="$(ls -1t "$REPO_ROOT"/target/wheels/torch_3fs-*-cp311-abi3-*.whl 2>/dev/null | head -n1 || true)"
    if [[ -n "$t3fs_wheel" ]]; then
        cp -f "$t3fs_wheel" "$wheels_dir/"
    else
        log "WARN: no torch_3fs wheel in $REPO_ROOT/target/wheels; build with maturin build --release"
    fi

    if [[ $FORCE == 1 || ! -f "$ASSETS_DIR/wheels.tar" || -n "$t3fs_wheel" ]]; then
        log "packing $ASSETS_DIR/wheels.tar"
        tar -cf "$ASSETS_DIR/wheels.tar" -C "$ASSETS_DIR" wheels
    fi
}

# ---------------------------------------------------------------------------
# APT deb closure
# ---------------------------------------------------------------------------
download_closure() {
    local dest="$1"
    shift
    local pkgs=("$@")
    mkdir -p "$dest"
    rm -f "$dest"/*.deb
    local cache
    cache="$(mktemp -d)"
    mkdir -p "$cache/archives/partial"
    # Empty dpkg status makes apt resolve the full dependency closure (including
    # virtual packages such as librdmacm1 -> librdmacm1t64) regardless of what
    # is installed on this local machine.
    if ! apt-get -o Debug::NoLocking=1 -o Dir::State::status=/dev/null \
        -o Dir::Cache="$cache" -o APT::Get::List-Cleanup=0 \
        --download-only -y --no-install-recommends install "${pkgs[@]}"; then
        rm -rf "$cache"
        die "apt download closure failed for: ${pkgs[*]} (run 'sudo apt-get update' locally and retry)"
    fi
    cp -f "$cache/archives"/*.deb "$dest"/
    local n
    n="$(ls "$cache/archives"/*.deb 2>/dev/null | wc -l)"
    rm -rf "$cache"
    log "apt closure for ${pkgs[*]} -> $dest ($n debs resolved)"
}

prepare_apt_generic() {
    local dest="$ASSETS_DIR/apt/generic"
    if [[ $FORCE == 1 || ! -f "$dest/.complete" || $(ls "$dest"/*.deb 2>/dev/null | wc -l) -eq 0 ]]; then
        log "downloading generic apt closure (Ubuntu 24.04 amd64)"
        download_closure "$dest" "${GENERIC_PKGS[@]}"
        touch "$dest/.complete"
    else
        log "generic apt debs already present in $dest"
    fi
}

prepare_apt_headers() {
    [[ -n "$KERNEL_VERSION" ]] || return 0
    local dest="$ASSETS_DIR/apt/headers-$KERNEL_VERSION"
    local hdr_pkg="linux-headers-$KERNEL_VERSION"
    if [[ $FORCE == 1 || ! -f "$dest/.complete" ]]; then
        if ! apt-cache show "$hdr_pkg" >/dev/null 2>&1; then
            die "package $hdr_pkg not found in local apt lists; run 'sudo apt-get update' locally (or choose an image whose kernel headers exist), then rerun"
        fi
        log "downloading kernel headers closure for $KERNEL_VERSION"
        download_closure "$dest" "$hdr_pkg"
        touch "$dest/.complete"
    else
        log "kernel headers debs already present in $dest"
    fi
}

build_apt_repo() {
    local stage="$ASSETS_DIR/.staging-apt"
    local suffix="${KERNEL_VERSION:-generic}"
    local tar_path="$ASSETS_DIR/apt-repo-$suffix.tar"
    rm -rf "$stage"
    mkdir -p "$stage"

    cp -a "$ASSETS_DIR/apt/generic"/*.deb "$stage"/
    {
        printf '%s\n' "${GENERIC_PKGS[@]}"
    } > "$stage/packages.list"
    if [[ -n "$KERNEL_VERSION" ]]; then
        cp -f "$ASSETS_DIR/apt/headers-$KERNEL_VERSION"/*.deb "$stage"/
        echo "linux-headers-$KERNEL_VERSION" >> "$stage/packages.list"
    fi

    if command -v apt-ftparchive >/dev/null 2>&1; then
        (cd "$stage" && apt-ftparchive packages . > Packages)
        (cd "$stage" && apt-ftparchive release . > Release)
    else
        (cd "$stage" && dpkg-scanpackages --multiversion . /dev/null > Packages)
        (cd "$stage" && gzip -c Packages > Release)
    fi
    gzip -9 -c "$stage/Packages" > "$stage/Packages.gz"

    log "packing $tar_path"
    tar -cf "$tar_path" -C "$stage" .
    rm -rf "$stage"
    log "apt repo tarball ready: $tar_path ($(du -h "$tar_path" | cut -f1))"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
mkdir -p "$ASSETS_DIR"
if [[ $SKIP_WHEELS == 0 ]]; then
    prepare_wheels
fi
if [[ $SKIP_APT == 0 ]]; then
    prepare_apt_generic
    prepare_apt_headers
    build_apt_repo
fi
log "offline assets ready under $ASSETS_DIR"
