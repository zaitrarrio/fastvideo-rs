#!/usr/bin/env bash
# The base images of every image this repository ships (docs/serve/images.md "Base images"): the stages of
# docker/gpucheck.Dockerfile where packages and toolchains are installed, published once per content hash as
#   <repo>:<stage>-<hash>
# (default repo ghcr.io/<owner>/fastvideo-rs-runtime, already public). Everything that runs apt-get, installs a
# toolchain or compiles llama.cpp lives in one of them; every compile stage and every deployed image stage of the
# Dockerfile is `FROM <base>` + COPY / cargo build and passes the published base back as a named build context
# (--build-context <stage>=docker-image://<repo>@<digest>), so the per-commit image jobs never run apt and every
# image, from any workflow, sits on the same layer digests.
#
#   stage                 holds                                          hash input (besides the UBUNTU pin)
#   base-build            Rust + CUDA nvcc + compilers + dev packages    "build base" section, both CUDA pins,
#                         of every compile stage                         rust-toolchain.toml
#   base-os               Ubuntu + codec libs + ffmpeg                   "shared base" section, both CUDA pins
#   base-cuda             base-os + CUDA 13.4 runtime libraries          (same)
#   base-serve-os         base-os + python3 + curl                       "serve base" + "shared base" sections, pins
#   base-serve-cuda       base-cuda + python3 + curl                     (same)
#   runtime-base          base-cuda + sshd/rsync/curl + CUPTI + cuDNN    "runtime base" + "shared base", pins
#   llama-server          the CUDA llama-server binary (scratch image)   "llama-server" section, pins
#   llama-server-static   the same, static CUDA runtime                  "llama-server-static" section, pins
#
#   base-images.sh hash [stage]        the content hash of a stage (default base-os)
#   base-images.sh tags [stage…]       "<stage> <tag>" lines (default: all stages)
#   base-images.sh ensure <stage…|all> resolve the tags of the stages (and, to build one, the stages it is FROM):
#                                      publish the missing ones (built on their published parents), unless
#                                      FV_BASE_REQUIRE=1: then build nothing and fail, naming the base-images
#                                      workflow, when a tag is missing. Appends "contexts" (name=docker-image://
#                                      repo@digest lines) and "hash" to $GITHUB_OUTPUT
#   base-images.sh contexts <stage…>   print the context lines of published bases (no build; status 1 if one is
#                                      missing)
#
# Published by .github/workflows/base-images.yml (`ensure all`, which both image workflows run first, as a
# reusable workflow, and which is dispatchable); consumed by serve-image.yml and gpucheck-runtime-image.yml with
# FV_BASE_REQUIRE=1.
#
# Env: FV_BASE_REPO (default ghcr.io/${GITHUB_REPOSITORY_OWNER:-zaitrarrio}/fastvideo-rs-runtime);
# FV_BASE_REQUIRE=1 (consume only: never build, fail on a missing tag); FV_BASE_FORCE=1 (build the named stages
# even when their tag exists: the tag then moves to the new image); FV_BASE_DISABLE=1 (no contexts: the stages
# build inline, unshared; local use); UBUNTU_MIRROR / UBUNTU_SECURITY_MIRROR (build args of the Dockerfile; empty:
# its default archive, scripts/ci/fv-apt.sh).
#
# Two runs that both find a new hash missing at the same moment both build it, and the later push wins the tag:
# images of the earlier one keep their own (still valid) base layers until their next build. Base changes are
# rare (a CUDA pin, the ffmpeg build, the Ubuntu digest, a toolchain bump), so this costs at most one extra ~1 GB
# pull per host, once.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DOCKERFILE="${FV_BASE_DOCKERFILE:-$ROOT/docker/gpucheck.Dockerfile}"
REPO="${FV_BASE_REPO:-ghcr.io/$(tr '[:upper:]' '[:lower:]' <<<"${GITHUB_REPOSITORY_OWNER:-zaitrarrio}")/fastvideo-rs-runtime}"
OUT="${GITHUB_OUTPUT:-/dev/null}"
log() { printf '[base %s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }

# Every published base, parents before children.
ALL_STAGES=(base-build base-os base-cuda base-serve-os base-serve-cuda runtime-base llama-server llama-server-static)
# The Dockerfile section a stage's content comes from ("# >>> <name>" ... "# <<< <name>").
declare -A SECTION=(
  [base-build]="build base" [base-os]="shared base" [base-cuda]="shared base"
  [base-serve-os]="serve base" [base-serve-cuda]="serve base" [runtime-base]="runtime base"
  [llama-server]="llama-server" [llama-server-static]="llama-server-static"
)
# Sections whose stages build on another section's: that section is hashed in too.
declare -A ALSO_HASHED=([serve base]="shared base" [runtime base]="shared base")
# The published stage a stage is `FROM` (passed as a build context when building it).
declare -A PARENT=([base-cuda]=base-os [base-serve-os]=base-os [base-serve-cuda]=base-cuda [runtime-base]=base-cuda)

known() { [[ " ${ALL_STAGES[*]} " == *" $1 "* ]]; }

section_of() {  # section_of <marker> -> the Dockerfile lines between its markers
  local section marker="$1"
  # the markers are matched whole: "llama-server" must not also open the "llama-server-static" section
  section="$(sed -n "/^# >>> $marker\([: ]\|\$\)/,/^# <<< $marker\$/p" "$DOCKERFILE")"
  [[ -n "$section" ]] || { log "no \"$marker\" section in $DOCKERFILE"; exit 2; }
  printf '%s\n' "$section"
}

cmd_hash() {
  local stage="${1:-base-os}" m
  known "$stage" || { log "unknown stage $stage (known: ${ALL_STAGES[*]})"; exit 2; }
  m="${SECTION[$stage]}"
  {
    grep -m1 '^ARG UBUNTU=' "$DOCKERFILE"
    section_of "$m"
    [[ -z "${ALSO_HASHED[$m]:-}" ]] || section_of "${ALSO_HASHED[$m]}"
    cat "$ROOT/scripts/gpu/cuda-13.pins" "$ROOT/scripts/gpu/cuda-13-runtime.pins"
    [[ "$stage" != base-build ]] || cat "$ROOT/rust-toolchain.toml"
  } | sha256sum | cut -c1-16
}

tag_of() { printf '%s:%s-%s' "$REPO" "$1" "$(cmd_hash "$1")"; }

# digest <ref> -> the manifest digest, or nothing when the tag does not exist
digest() {
  docker buildx imagetools inspect "$1" --format '{{json .Manifest}}' 2>/dev/null | jq -r '.digest // empty' || true
}

build() {  # build <stage> <tag> [context lines…] -> digest
  local stage="$1" tag="$2" meta args=() c
  shift 2
  for c in "$@"; do args+=(--build-context "$c"); done
  [[ -z "${UBUNTU_MIRROR:-}" ]] || args+=(--build-arg "UBUNTU_MIRROR=$UBUNTU_MIRROR")
  [[ -z "${UBUNTU_SECURITY_MIRROR:-}" ]] || args+=(--build-arg "UBUNTU_SECURITY_MIRROR=$UBUNTU_SECURITY_MIRROR")
  meta="$(mktemp)"
  log "building $stage -> $tag"
  docker buildx build "$ROOT" -f "$DOCKERFILE" --target "$stage" --platform linux/amd64 \
    --provenance=false --sbom=false \
    --label "org.opencontainers.image.revision=${GITHUB_SHA:-unknown}" \
    --label "dev.fastvideo.base=$stage" \
    --cache-from "type=registry,ref=$REPO:buildcache-base-$stage" \
    --cache-to "type=registry,ref=$REPO:buildcache-base-$stage,mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true" \
    ${args[@]+"${args[@]}"} \
    --output "type=image,name=$tag,push=true,compression=gzip,oci-mediatypes=true" \
    --metadata-file "$meta" >&2
  jq -r '."containerimage.digest"' "$meta"
  rm -f "$meta"
}

# expand <stage|all>… -> the stages, each after the stage it is FROM, once
expand() {
  local out=() x s
  add() { [[ " ${out[*]:-} " == *" $1 "* ]] || { [[ -z "${PARENT[$1]:-}" ]] || add "${PARENT[$1]}"; out+=("$1"); }; }
  for x in "$@"; do
    if [[ "$x" == all ]]; then for s in "${ALL_STAGES[@]}"; do add "$s"; done; continue; fi
    known "$x" || { log "unknown stage $x (known: ${ALL_STAGES[*]})"; return 1; }
    add "$x"
  done
  printf '%s\n' "${out[@]}"
}

missing_hint() {
  echo "::error title=Base image missing::$1 is not published. The per-commit image jobs do not build bases (that would run apt-get on the runner): run the base-images workflow for this commit (Actions > base-images > Run workflow on the branch, or: gh workflow run base-images.yml --ref <branch>). A push that changes a base's inputs (docker/gpucheck.Dockerfile's base sections, scripts/gpu/cuda-13*.pins, rust-toolchain.toml, scripts/ci/base-images.sh) runs it first through the image workflows' 'bases' job (docs/serve/images.md 'Base images')."
}

# resolve <stage|all>… -> context lines on stdout; builds missing stages unless FV_BASE_REQUIRE=1
resolve() {
  local want_build=1 stage tag d lines=() stages p x listed
  [[ "${FV_BASE_REQUIRE:-0}" != 1 ]] || want_build=0
  if [[ "$want_build" == 1 ]]; then
    listed="$(expand "$@")" || return 1
  else
    listed="$(for x in "$@"; do if [[ "$x" == all ]]; then printf '%s\n' "${ALL_STAGES[@]}"; else echo "$x"; fi; done | awk '!s[$0]++')"
    for stage in $listed; do known "$stage" || { log "unknown stage $stage (known: ${ALL_STAGES[*]})"; return 1; }; done
  fi
  read -r -a stages <<<"$(tr '\n' ' ' <<<"$listed")"
  declare -A have=()
  for stage in "${stages[@]}"; do
    tag="$(tag_of "$stage")"
    d="$(digest "$tag")"
    if [[ -z "$d" || ( "${FV_BASE_FORCE:-0}" == 1 && "$want_build" == 1 ) ]]; then
      if [[ "$want_build" != 1 ]]; then
        missing_hint "$tag" >&2
        log "$tag is not published"
        return 1
      fi
      # a stage builds on its published parent (a named context), everything else it needs is in its own sections
      p=()
      [[ -z "${PARENT[$stage]:-}" ]] || p=("${have[${PARENT[$stage]}]}")
      d="$(build "$stage" "$tag" ${p[@]+"${p[@]}"})"
      [[ "$d" == sha256:* ]] || { log "$stage: no digest from the build"; return 1; }
      log "published $tag@$d"
    else
      log "reusing $tag@$d"
    fi
    have[$stage]="$stage=docker-image://$REPO@$d"
    lines+=("${have[$stage]}")
  done
  printf '%s\n' "${lines[@]}"
}

cmd_ensure() {
  local ctx h
  h="$(cmd_hash)"
  [[ $# -gt 0 ]] || { log "ensure: name the stages (or all): ${ALL_STAGES[*]}"; exit 2; }
  if [[ "${FV_BASE_DISABLE:-0}" == 1 ]]; then
    log "FV_BASE_DISABLE=1: base stages build inline"
    printf 'hash=%s\ncontexts=\n' "$h" >>"$OUT"
    return 0
  fi
  if ! ctx="$(resolve "$@")"; then
    echo "::error title=Base images::could not publish or resolve $REPO:{$*}"
    exit 1
  fi
  echo "::notice title=Base images::$(tr '\n' ' ' <<<"$ctx")"
  {
    echo "hash=$h"
    echo "contexts<<FV_EOF"
    printf '%s\n' "$ctx"
    echo "FV_EOF"
  } >>"$OUT"
}

cmd_tags() {
  local s
  for s in "${@:-${ALL_STAGES[@]}}"; do known "$s" || { log "unknown stage $s"; exit 2; }; printf '%s %s\n' "$s" "$(tag_of "$s")"; done
}

case "${1:-}" in
  hash) shift; cmd_hash "$@" ;;
  tags) shift; cmd_tags "$@" ;;
  ensure) shift; cmd_ensure "$@" ;;
  contexts) shift; FV_BASE_REQUIRE=1 resolve "$@" ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
esac
