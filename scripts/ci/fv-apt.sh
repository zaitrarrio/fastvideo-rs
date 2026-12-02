#!/bin/sh
# apt for the RUN steps of docker/gpucheck.Dockerfile's base stages: the one place the Dockerfile talks to a
# package archive, so every step retries the same way and a mirror switch is one setting
# (docs/serve/images.md "Base images"). Mounted for the one RUN that needs it, never copied into an image:
#
#   RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
#       sh /dev/shm/fv-apt.sh [--cuda] [--allow-downgrades] <package>...
#
# It runs `apt-get update` + `apt-get install -y --no-install-recommends <package>...` as one unit and repeats the
# whole unit (up to FV_APT_ATTEMPTS, default 5, 20 s * n apart: a runner that cannot reach archive.ubuntu.com for a
# minute is the failure this exists for) after apt's own per-file retries (Acquire::Retries=5, 30 s timeouts).
# Afterwards nothing of apt is left in the layer: no lists, no cache, no dpkg *-old files, no logs.
#
#   --cuda             first add NVIDIA's CUDA repository for Ubuntu 22.04 (cuda-keyring, fetched with retries)
#   --allow-downgrades pass it to the install (the pinned CUDA packages: scripts/gpu/cuda-13.pins)
#
# Env: UBUNTU_MIRROR (default http://archive.ubuntu.com/ubuntu) and UBUNTU_SECURITY_MIRROR (default: the same
# mirror when UBUNTU_MIRROR is set, else http://security.ubuntu.com/ubuntu) replace the archive in
# /etc/apt/sources.list for the one run and are restored afterwards, so the image never records the mirror.
# Not part of any base's content hash (scripts/ci/base-images.sh): it changes how packages are fetched, not which.
set -eu
export DEBIAN_FRONTEND=noninteractive
cuda=0 down=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cuda) cuda=1 ;;
    --allow-downgrades) down=--allow-downgrades ;;
    --) shift; break ;;
    -*) echo "fv-apt: unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done
[ $# -gt 0 ] || { echo "fv-apt: no packages" >&2; exit 2; }

arch=http://archive.ubuntu.com/ubuntu sec=http://security.ubuntu.com/ubuntu
mirror="${UBUNTU_MIRROR:-$arch}"
mirror="${mirror%/}"
if [ "$mirror" != "$arch" ]; then smirror="${UBUNTU_SECURITY_MIRROR:-$mirror}"; else smirror="${UBUNTU_SECURITY_MIRROR:-$sec}"; fi
smirror="${smirror%/}"
# FV_APT_ROOT (default empty) prefixes every path: the offline test (scripts/ci/test_base_images.sh) runs it in a sandbox.
R="${FV_APT_ROOT:-}"
src="$R/etc/apt/sources.list" bak="${FV_APT_TMP:-/dev/shm}/fv-sources.list"
restore() {
  [ ! -f "$bak" ] || { cp "$bak" "$src"; rm -f "$bak"; }
  rm -rf "$R"/var/lib/apt/lists/* "$R"/var/cache/apt/* "$R"/var/cache/debconf/*-old "$R"/var/lib/dpkg/*-old \
    "$R"/var/log/dpkg.log "$R"/var/log/apt "$R"/var/log/alternatives.log "$R"/tmp/cuda-keyring.deb
}
trap restore EXIT
if [ "$mirror" != "$arch" ] || [ "$smirror" != "$sec" ]; then
  [ -f "$src" ] || { echo "fv-apt: no $src to point at $mirror" >&2; exit 2; }
  cp "$src" "$bak"
  sed -i "s#$arch#$mirror#g; s#$sec#$smirror#g" "$src"
  echo "fv-apt: archive $mirror, security $smirror" >&2
fi

OPTS="-o Acquire::Retries=5 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30"
attempt() {
  # shellcheck disable=SC2086 # OPTS is a word list
  apt-get $OPTS update || return 1
  if [ "$cuda" = 1 ]; then
    # shellcheck disable=SC2086
    apt-get $OPTS install -y --no-install-recommends ca-certificates wget || return 1
    wget -q --tries=5 --waitretry=5 --timeout=30 -O "$R/tmp/cuda-keyring.deb" \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb || return 1
    dpkg -i "$R/tmp/cuda-keyring.deb" || return 1
    rm -f "$R/tmp/cuda-keyring.deb"
    # shellcheck disable=SC2086
    apt-get $OPTS update || return 1
  fi
  # shellcheck disable=SC2086
  apt-get $OPTS install -y --no-install-recommends $down "$@"
}
n=0
until attempt "$@"; do
  n=$((n + 1))
  if [ "$n" -ge "${FV_APT_ATTEMPTS:-5}" ]; then
    echo "fv-apt: giving up after $n attempts (archive $mirror)" >&2
    exit 1
  fi
  echo "fv-apt: attempt $n failed; retrying in $((n * 20)) s" >&2
  rm -rf "$R"/var/lib/apt/lists/*
  sleep $((n * 20))
done
