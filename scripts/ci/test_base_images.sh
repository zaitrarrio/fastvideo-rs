#!/usr/bin/env bash
# Offline checks of the base-image mechanism (docs/serve/images.md "Base images"): scripts/ci/base-images.sh (content
# hashes, what `ensure` builds and in which order, FV_BASE_REQUIRE), scripts/ci/fv-apt.sh (retries, mirror) and the
# invariants of docker/gpucheck.Dockerfile (no package manager outside the base stages). A stand-in `docker` plays the
# registry and the builder; no Docker, no network.   bash scripts/ci/test_base_images.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
PASS=0 FAIL=0
ok() { PASS=$((PASS + 1)); printf 'ok   %s\n' "$1"; }
bad() { FAIL=$((FAIL + 1)); printf 'FAIL %s\n' "$1"; [[ -z "${2:-}" ]] || printf '%s\n' "$2" | sed 's/^/     /' | tail -20; }
check() { if [[ "$2" == "$3" ]]; then ok "$1"; else bad "$1" "expected: $2"$'\n'"got:      $3"; fi; }
DF="$ROOT/docker/gpucheck.Dockerfile"

# ---- the Dockerfile ------------------------------------------------------------------------------------------------
stage_body() { awk -v s="$1" '/^FROM /{on = ($0 ~ " AS " s "$")} on' "$DF"; }
stage_from() { sed -n "s/^FROM \([^ ]*\) AS $1\$/\1/p" "$DF"; }
for st in base-build base-os base-cuda base-serve-os base-serve-cuda runtime-base llama-server llama-server-static; do
  [[ -n "$(stage_from "$st")" ]] && ok "the Dockerfile has the base stage $st" || bad "no stage $st in the Dockerfile"
done
for pair in builder:base-build runtime:runtime-base serve-cuda:base-serve-cuda serve-cuda-static:base-serve-os serve-cpu:base-os base-cuda:base-os \
            base-serve-os:base-os base-serve-cuda:base-cuda runtime-base:base-cuda serve:runtime; do
  check "stage ${pair%%:*} is FROM ${pair##*:}" "${pair##*:}" "$(stage_from "${pair%%:*}")"
done
# Compile and deployed stages: no package manager, no toolchain download, no pip.
for st in builder hf-fm oxide build lab-build serve-build static-build boot-build cpu-build runtime serve serve-cuda serve-cuda-static serve-cpu; do
  body="$(stage_body "$st" | grep -v '^ *#')"
  [[ -n "$body" ]] || { bad "stage $st not found"; continue; }
  if grep -qE 'apt-get|apt |dpkg|fv-apt|rustup|pip3? |wget |sh\.rustup\.rs|cuda-keyring' <<<"$body"; then
    bad "stage $st installs packages or a toolchain" "$(grep -nE 'apt-get|apt |dpkg|fv-apt|rustup|pip3? |wget |sh\.rustup\.rs|cuda-keyring' <<<"$body")"
  else ok "stage $st runs no package manager and downloads no toolchain"; fi
done
# Every apt user mounts the retry script where no layer keeps it (/dev/shm is not part of a layer).
bad_mounts="$(grep -n 'fv-apt.sh' "$DF" | grep -v '^[0-9]*: *#' | grep 'mount=' | grep -vc 'target=/dev/shm/fv-apt.sh')"
check "every fv-apt.sh mount is on /dev/shm" 0 "${bad_mounts:-0}"
check "no RUN calls apt-get directly (they all go through fv-apt.sh)" 0 "$(grep -v '^ *#' "$DF" | grep -c 'apt-get')"
for m in "build base" "shared base" "serve base" "runtime base" "llama-server" "llama-server-static"; do
  o="$(grep -c "^# >>> $m\([: ]\|\$\)" "$DF")" c="$(grep -c "^# <<< $m\$" "$DF")"
  check "section \"$m\" opens and closes once" "1 1" "$o $c"
done

# ---- content hashes (a sandbox copy of the inputs) -----------------------------------------------------------------
mk() { # mk <dir>: a copy of the files base-images.sh hashes
  mkdir -p "$1/scripts/ci" "$1/scripts/gpu" "$1/docker"
  cp "$HERE/base-images.sh" "$1/scripts/ci/"
  cp "$ROOT/scripts/gpu/cuda-13.pins" "$ROOT/scripts/gpu/cuda-13-runtime.pins" "$1/scripts/gpu/"
  cp "$ROOT/rust-toolchain.toml" "$1/"
  cp "$DF" "$1/docker/"
}
mk "$T/a"
H() { bash "$T/a/scripts/ci/base-images.sh" hash "$1"; }
declare -A h0
for st in base-build base-os base-cuda base-serve-os base-serve-cuda runtime-base llama-server llama-server-static; do h0[$st]="$(H $st)"; done
check "base-os and base-cuda share a hash" "${h0[base-os]}" "${h0[base-cuda]}"
check "base-serve-os and base-serve-cuda share a hash" "${h0[base-serve-os]}" "${h0[base-serve-cuda]}"
distinct="$(printf '%s\n' "${h0[base-build]}" "${h0[base-os]}" "${h0[base-serve-os]}" "${h0[runtime-base]}" "${h0[llama-server]}" "${h0[llama-server-static]}" | sort -u | wc -l)"
check "the six sections have six different hashes" 6 "$distinct"
changes() { # changes <label> <sed expr on the Dockerfile> <expected: space list of stages whose hash moves>
  local label="$1" expr="$2" want="$3" st moved=""
  rm -rf "$T/b"; mk "$T/b"
  sed -i "$expr" "$T/b/docker/gpucheck.Dockerfile"
  cmp -s "$T/b/docker/gpucheck.Dockerfile" "$DF" && { bad "$label: the edit changed nothing"; return; }
  for st in base-build base-os base-cuda base-serve-os base-serve-cuda runtime-base llama-server llama-server-static; do
    [[ "$(bash "$T/b/scripts/ci/base-images.sh" hash "$st")" == "${h0[$st]}" ]] || moved+="$st "
  done
  check "$label moves: ${want:-nothing}" "$want" "${moved% }"
}
changes "an edit inside the shared base (ffmpeg pin)" 's/^ARG FFMPEG_VERSION=.*/ARG FFMPEG_VERSION=9.9.9/' "base-os base-cuda base-serve-os base-serve-cuda runtime-base"
changes "an edit inside the serve base" '/^FROM base-os AS base-serve-os/,/^# <<< serve base/ s/python3 curl/python3 curl ca-certificates/' "base-serve-os base-serve-cuda"
changes "an edit inside the runtime base" 's/openssh-server rsync curl/openssh-server rsync curl tar/' "runtime-base"
changes "an edit inside the build base" 's/ nasm curl wget / nasm curl wget gdb /' "base-build"
changes "an llama-server edit" '/^FROM \${UBUNTU} AS llama-build$/,/^FROM scratch AS llama-server$/ s/^ARG LLAMA_CPP_TAG=.*/ARG LLAMA_CPP_TAG=b1/' "llama-server"
changes "an edit of a deployed stage (serve-cuda's ENV)" 's/^ENV FV_VARIANT=cuda$/ENV FV_VARIANT=cuda FOO=1/' ""
changes "an edit of the mirror ARG" 's#^ARG UBUNTU_MIRROR=.*#ARG UBUNTU_MIRROR=http://mirror.example/ubuntu#' ""
changes "an edit of the Ubuntu pin" 's/^\(ARG UBUNTU=ubuntu:22.04@sha256:\)5ec/\1aaa/' "base-build base-os base-cuda base-serve-os base-serve-cuda runtime-base llama-server llama-server-static"
rm -rf "$T/b"; mk "$T/b"; echo 'channel = "nightly"' >"$T/b/rust-toolchain.toml"
moved=""; for st in base-build base-os runtime-base llama-server; do [[ "$(bash "$T/b/scripts/ci/base-images.sh" hash "$st")" == "${h0[$st]}" ]] || moved+="$st "; done
check "rust-toolchain.toml moves: base-build only" "base-build" "${moved% }"
rm -rf "$T/b"; mk "$T/b"; echo 'CUDA_CUDART_PKG=cuda-cudart-13-4=13.4.99-1' >>"$T/b/scripts/gpu/cuda-13-runtime.pins"
moved=""; for st in base-build base-os runtime-base llama-server; do [[ "$(bash "$T/b/scripts/ci/base-images.sh" hash "$st")" == "${h0[$st]}" ]] || moved+="$st "; done
check "a CUDA pin moves every base" "base-build base-os runtime-base llama-server" "${moved% }"
check "an unknown stage is refused" 2 "$(bash "$HERE/base-images.sh" hash nonesuch >/dev/null 2>&1; echo $?)"

# ---- ensure: what it builds, in which order, and FV_BASE_REQUIRE ---------------------------------------------------
mkdir -p "$T/bin"
cat >"$T/bin/docker" <<'SH'
#!/usr/bin/env bash
# a registry (the file "published": one tag per line) and a builder that publishes what it is asked to build
echo "docker $*" >>"$FAKE_DIR/calls"
[[ "$1 $2 $3" == "buildx imagetools inspect" ]] && {
  tag="$4"
  grep -qxF "$tag" "$FAKE_DIR/published" || exit 1
  echo "{\"digest\":\"sha256:reg-${tag##*:}\"}"; exit 0; }
[[ "$1 $2" == "buildx build" ]] && {
  meta="" name="" target=""
  while (($#)); do case "$1" in --metadata-file) meta="$2"; shift 2 ;; --output) name="${2#*name=}"; name="${name%%,*}"; shift 2 ;; --target) target="$2"; shift 2 ;; *) shift ;; esac; done
  [[ "${FAKE_BUILD_FAIL:-}" == "$target" ]] && exit 1
  echo "$name" >>"$FAKE_DIR/published"
  echo "{\"containerimage.digest\":\"sha256:built-$target\"}" >"$meta"; exit 0; }
exit 0
SH
chmod +x "$T/bin/docker"
run() { # run <env…> -- <args…>  -> RC, OUT (stdout+stderr), GH (the $GITHUB_OUTPUT file)
  : >"$T/calls"; : >"$T/gh"
  local envs=()
  while [[ "$1" != -- ]]; do envs+=("$1"); shift; done; shift
  OUT="$(env PATH="$T/bin:$PATH" FAKE_DIR="$T" GITHUB_OUTPUT="$T/gh" "${envs[@]}" bash "$HERE/base-images.sh" "$@" 2>&1)"
  RC=$?
}
builds() { grep '^docker buildx build' "$T/calls" | sed 's/.*--target \([^ ]*\).*/\1/' | paste -sd' '; }
: >"$T/published"

run FV_BASE_REQUIRE=1 -- ensure base-os runtime-base
[[ "$RC" == 1 && "$OUT" == *"::error title=Base image missing::"*"base-os-"*"base-images workflow"* && -z "$(builds)" ]] \
  && ok "FV_BASE_REQUIRE=1 with a missing tag: fails, names the base-images workflow, builds nothing" || bad "require/missing: rc=$RC builds=[$(builds)]" "$OUT"

run -- ensure base-serve-cuda
check "ensure builds a stage on its published parents, parents first" "base-os base-cuda base-serve-cuda" "$(builds)"
grep -q -- '--target base-cuda .*--build-context base-os=docker-image://ghcr.io/zaitrarrio/fastvideo-rs-runtime@sha256:built-base-os' "$T/calls" \
  && ok "base-cuda is built on the published base-os (named context by digest)" || bad "base-cuda built without the base-os context" "$(grep 'target base-cuda' "$T/calls")"
grep -q -- '--target base-serve-cuda .*--build-context base-cuda=docker-image://[^ ]*@sha256:built-base-cuda' "$T/calls" \
  && ok "base-serve-cuda is built on the published base-cuda" || bad "base-serve-cuda built without the base-cuda context"
[[ "$RC" == 0 && "$(grep -c '^contexts<<' "$T/gh")" == 1 ]] && ok "ensure writes the contexts to GITHUB_OUTPUT" || bad "ensure output" "$(cat "$T/gh")"

run -- ensure base-serve-cuda
[[ "$RC" == 0 && -z "$(builds)" && "$OUT" == *"reusing"* ]] && ok "a second ensure builds nothing" || bad "second ensure built: [$(builds)]" "$OUT"

run FV_BASE_REQUIRE=1 -- ensure base-serve-cuda
[[ "$RC" == 0 && -z "$(builds)" ]] && ok "FV_BASE_REQUIRE=1 with the tag published: resolves it" || bad "require/published: rc=$RC" "$OUT"
mapfile -t ctx < <(sed -n '/^contexts<</,/^FV_EOF/p' "$T/gh" | sed '1d;$d')
check "FV_BASE_REQUIRE=1 returns just the named stage" "base-serve-cuda=docker-image://ghcr.io/zaitrarrio/fastvideo-rs-runtime@sha256:reg-base-serve-cuda-${h0[base-serve-cuda]}" "${ctx[*]}"

run FV_BASE_REQUIRE=1 -- ensure all
[[ "$RC" == 1 && -z "$(builds)" ]] && ok "FV_BASE_REQUIRE=1 ensure all fails while some base is missing" || bad "require all: rc=$RC" "$OUT"

run UBUNTU_MIRROR=http://mirror.example/ubuntu -- ensure all
check "ensure all publishes the missing bases, each parent before its children" \
  "base-build base-serve-os runtime-base llama-server llama-server-static" "$(builds)"
grep -q -- '--target base-build .*--build-arg UBUNTU_MIRROR=http://mirror.example/ubuntu' "$T/calls" \
  && ok "UBUNTU_MIRROR reaches the build as a build arg" || bad "UBUNTU_MIRROR not passed" "$(grep 'target base-build' "$T/calls")"
! grep -q -- '--build-arg UBUNTU_SECURITY_MIRROR' "$T/calls" && ok "no security mirror arg unless set" || bad "UBUNTU_SECURITY_MIRROR passed unset"
n="$(grep -c 'dev.fastvideo.base=' "$T/calls")"; check "every build is labelled with its stage" 5 "$n"

run FV_BASE_REQUIRE=1 -- ensure base-os base-serve-os base-serve-cuda runtime-base llama-server llama-server-static base-build
[[ "$RC" == 0 && -z "$(builds)" ]] && ok "the image jobs' resolve-only call passes once every base exists" || bad "image-job resolve: rc=$RC" "$OUT"
[[ "$(sed -n '/^contexts<</,/^FV_EOF/p' "$T/gh" | grep -c 'docker-image://')" == 7 ]] && ok "it returns one context per stage" || bad "context count" "$(cat "$T/gh")"

run FV_BASE_FORCE=1 -- ensure base-build
check "FV_BASE_FORCE=1 rebuilds a published stage" "base-build" "$(builds)"
run FV_BASE_FAIL=1 FAKE_BUILD_FAIL=base-os -- ensure base-os
: >"$T/published"; run FAKE_BUILD_FAIL=base-os -- ensure base-cuda
[[ "$RC" == 1 && "$OUT" == *"::error title=Base images::"* ]] && ok "a failing build fails ensure" || bad "failing build: rc=$RC" "$OUT"
run FV_BASE_DISABLE=1 -- ensure all
[[ "$RC" == 0 && -z "$(builds)" && "$(cat "$T/gh")" == "hash=${h0[base-os]}"$'\n'"contexts=" ]] && ok "FV_BASE_DISABLE=1: no contexts, nothing built" || bad "disable: rc=$RC" "$(cat "$T/gh")"
run -- ensure
[[ "$RC" == 2 ]] && ok "ensure without stages is refused" || bad "ensure without stages: rc=$RC"
run -- ensure nonesuch
[[ "$RC" == 1 ]] && ok "an unknown stage is refused" || bad "unknown stage: rc=$RC" "$OUT"

# ---- fv-apt.sh: retries and the mirror ------------------------------------------------------------------------------
mkdir -p "$T/apt/bin" "$T/apt/root/etc/apt" "$T/apt/root/var/lib/apt/lists" "$T/apt/root/var/cache/apt" "$T/apt/root/tmp" "$T/apt/tmp"
cat >"$T/apt/bin/apt-get" <<'SH'
#!/bin/sh
echo "apt-get $*" >>"$FAKE_APT/calls"
# the stand-in keeps lists and a cache, like the real one
mkdir -p "$FV_APT_ROOT/var/lib/apt/lists" "$FV_APT_ROOT/var/cache/apt"; echo x >"$FV_APT_ROOT/var/lib/apt/lists/x"; echo x >"$FV_APT_ROOT/var/cache/apt/pkgcache.bin"
case " $* " in
  *" update "*) n=$(cat "$FAKE_APT/update-fails" 2>/dev/null || echo 0)
    if [ "$n" -gt 0 ]; then echo $((n - 1)) >"$FAKE_APT/update-fails"; echo "Err: archive.ubuntu.com timed out" >&2; exit 100; fi ;;
esac
cp "$FV_APT_ROOT/etc/apt/sources.list" "$FAKE_APT/sources-seen" 2>/dev/null || true
exit 0
SH
printf '#!/bin/sh\necho "wget $*" >>"$FAKE_APT/calls"; while [ $# -gt 0 ]; do [ "$1" = -O ] && o="$2"; shift; done; : >"$o"\n' >"$T/apt/bin/wget"
printf '#!/bin/sh\necho "dpkg $*" >>"$FAKE_APT/calls"\n' >"$T/apt/bin/dpkg"
printf '#!/bin/sh\necho "sleep $*" >>"$FAKE_APT/calls"\n' >"$T/apt/bin/sleep"
chmod +x "$T/apt/bin/"*
apt() { # apt <env…> -- <fv-apt args…>
  : >"$T/apt/calls"; rm -f "$T/apt/sources-seen"
  printf 'deb http://archive.ubuntu.com/ubuntu/ jammy main\ndeb http://security.ubuntu.com/ubuntu jammy-security main\n' >"$T/apt/root/etc/apt/sources.list"
  local envs=()
  while [[ "$1" != -- ]]; do envs+=("$1"); shift; done; shift
  OUT="$(env PATH="$T/apt/bin:$PATH" FAKE_APT="$T/apt" FV_APT_ROOT="$T/apt/root" FV_APT_TMP="$T/apt/tmp" "${envs[@]}" sh "$HERE/fv-apt.sh" "$@" 2>&1)"
  RC=$?
}
echo 2 >"$T/apt/update-fails"
apt -- python3 curl
[[ "$RC" == 0 && "$(grep -c 'apt-get.* update' "$T/apt/calls")" == 3 && "$OUT" == *"attempt 1 failed"* && "$OUT" == *"attempt 2 failed"* ]] \
  && ok "a failing apt-get update is retried as a unit until it works" || bad "retry: rc=$RC" "$OUT"
grep -q 'sleep 20' "$T/apt/calls" && grep -q 'sleep 40' "$T/apt/calls" && ok "the retries back off (20 s, 40 s)" || bad "no back-off" "$(cat "$T/apt/calls")"
grep -q 'apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 install -y --no-install-recommends python3 curl' "$T/apt/calls" \
  && ok "apt gets Retries=5 and timeouts" || bad "apt options" "$(cat "$T/apt/calls")"
echo 9 >"$T/apt/update-fails"
apt FV_APT_ATTEMPTS=3 -- python3
[[ "$RC" == 1 && "$OUT" == *"giving up after 3 attempts"* ]] && ok "it gives up after FV_APT_ATTEMPTS" || bad "give up: rc=$RC" "$OUT"
echo 0 >"$T/apt/update-fails"
apt -- python3
[[ -z "$(find "$T/apt/root/var/lib/apt/lists" "$T/apt/root/var/cache/apt" -type f)" ]] && ok "no apt lists or cache are left in the layer" || bad "residue" "$(find "$T/apt/root/var/lib/apt/lists" "$T/apt/root/var/cache/apt" -type f)"
grep -q 'archive.ubuntu.com' "$T/apt/sources-seen" && ok "default: the archive of the pinned Ubuntu" || bad "default mirror" "$(cat "$T/apt/sources-seen")"
apt UBUNTU_MIRROR=http://mirror.example/ubuntu/ -- python3
grep -q '^deb http://mirror.example/ubuntu/\? jammy main' "$T/apt/sources-seen" && grep -q '^deb http://mirror.example/ubuntu jammy-security main' "$T/apt/sources-seen" \
  && ok "UBUNTU_MIRROR switches archive and security pocket (one setting)" || bad "mirror switch" "$(cat "$T/apt/sources-seen")"
grep -q archive.ubuntu.com "$T/apt/root/etc/apt/sources.list" && ok "sources.list is restored afterwards (the image never records the mirror)" || bad "sources.list not restored" "$(cat "$T/apt/root/etc/apt/sources.list")"
apt UBUNTU_MIRROR=http://mirror.example/ubuntu UBUNTU_SECURITY_MIRROR=http://sec.example/ubuntu -- python3
grep -q 'sec.example' "$T/apt/sources-seen" && ok "UBUNTU_SECURITY_MIRROR overrides the security pocket" || bad "security mirror" "$(cat "$T/apt/sources-seen")"
apt -- --cuda --allow-downgrades "cuda-nvcc-13-4=13.4.92-1"
[[ "$RC" == 0 ]] && grep -q 'wget .*cuda-keyring_1.1-1_all.deb' "$T/apt/calls" && grep -q 'dpkg -i' "$T/apt/calls" \
  && grep -q 'install -y --no-install-recommends --allow-downgrades cuda-nvcc-13-4=13.4.92-1' "$T/apt/calls" \
  && ok "--cuda adds NVIDIA's repository (with wget retries), --allow-downgrades reaches the install" || bad "--cuda" "$OUT"$'\n'"$(cat "$T/apt/calls")"
apt -- ; [[ "$RC" == 2 ]] && ok "no packages is refused" || bad "no packages: rc=$RC"

# ---- syntax ----------------------------------------------------------------------------------------------------------
for f in base-images.sh test_base_images.sh; do bash -n "$HERE/$f" && ok "bash -n $f" || bad "bash -n $f"; done
dash -n "$HERE/fv-apt.sh" 2>/dev/null && ok "sh -n fv-apt.sh (dash)" || { sh -n "$HERE/fv-apt.sh" && ok "sh -n fv-apt.sh" || bad "sh -n fv-apt.sh"; }

printf '\ntest_base_images: %d passed, %d failed\n' "$PASS" "$FAIL"
[[ "$FAIL" == 0 ]]
