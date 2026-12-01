# syntax=docker/dockerfile:1.7
# fv-gpucheck images. Built locally by scripts/gpu/docker.sh and in CI by
# .github/workflows/gpucheck-runtime-image.yml and serve-image.yml; see scripts/gpu/README.md.
#
# Package installs happen in ONE place: the base stages below, built and published once per content hash by
# .github/workflows/base-images.yml (scripts/ci/base-images.sh, docs/serve/images.md "Base images"), with
# retries (scripts/ci/fv-apt.sh) and one mirror setting (ARG UBUNTU_MIRROR). The per-commit image jobs pass the
# published bases back as named build contexts (`--build-context base-build=docker-image://...`), so every
# stage after them is `FROM <base>` + COPY / cargo build and runs no apt-get and downloads no toolchain.
#
# base-build  Ubuntu 22.04 + the compilers, Rust (rust-toolchain.toml), CUDA 13.4 nvcc / NVRTC / tileiras and the
#          toolkit's dev packages every compile stage needs. `builder` is its name for the compile stages.
# builder  = base-build. Builds `fv-gpucheck --features cuda,cudnn-ref` with per-SM cubins compiled ahead of
#          time by build.rs (cudarc still loads the CUDA *libraries* at run time), and
#          runs everything that needs no GPU: unit tests, the compile gates,
#          CPU-path reference dumps.
# hf-fm    Builds the Rust HuggingFace downloader (hf-fetch-model --features cli).
# oxide    Tile-IR NVFP4 GEMM cubins (cutile-rs + tileiras, no GPU) for sm_100/120.
# build    Compiles the release binary from the repo (CI path), embedding them.
# binary   The binary + build id. Locally overridden with
#          `--build-context binary=artifacts/gpucheck/dist` to reuse `docker.sh dist`.
# runtime  What a GPU box runs (ghcr.io/zaitrarrio/fastvideo-rs-runtime): the
#          runtime-base stack (base-cuda: pinned CUDA 13.4 libraries,
#          scripts/gpu/cuda-13.pins; + ssh/rsync/curl, CUPTI, cuDNN) + hf-fm + the
#          binary and scripts, in thin layers. Layout: "Runtime images" below.
#          (fv-gpucheck is built with `cudnn-ref`, ADR-0024 step 3d: cuDNN as the
#          reference of its compare rows; it is the only image with cuDNN.)
#
# Prebuilt binaries (CI default, docs/serve/images.md "Prebuilt binaries"):
# the build pod compiles and tests every Rust binary and the oxide cubins,
# published as a tools release (`tools-v<X.Y.Z>` on GitHub Releases,
# scripts/ci/tools-release.sh, docs/dev/tools-releases.md), and the workflows
# pass the downloaded directories as named build contexts that REPLACE the
# compile stages, so only the lean stages below run and nothing compiles:
#   --build-context oxide=<dir>          <dir>/out/oxide/        (stage oxide)
#   --build-context binary=<dir>         <dir>/fv-gpucheck{,.build-id} (binary)
#   --build-context hf-fm=<dir>          <dir>/out/hf-fm, hf-fetch-model (hf-fm)
#   --build-context serve-build=<dir>    <dir>/out/fv-serve{,.features} (serve-build)
#   --build-context cpu-build=<dir>      <dir>/out/fv-serve{,.features} (cpu-build)
#   --build-context boot-build=<dir>     <dir>/out/fv-boot (boot-build; scripts/ci/prebuilt.sh passes it
#                                        when the release's serve set carries fv-boot: tools releases
#                                        from before fv-boot do not, and this stage then compiles it)
#   --build-context lab-build=<dir>      <dir>/out/fv-lab (lab-build; prebuilt.sh passes it when the
#                                        release's gpucheck set carries fv-lab and the release is this
#                                        commit's or a pin, ADR-0019 §20; else it compiles)
# Without them (no usable tools release) the stages compile here, on base-build.

# The base of every image, pinned so the shared layers only change
# when this line does (scripts/ci/base-images.sh hashes it).
ARG UBUNTU=ubuntu:22.04@sha256:5ec03bb3441e8b0bf3b4f9cd4629a1ae763010dc3035bb8da3ae6cf026486401
# The Ubuntu archive every base build installs from (scripts/ci/fv-apt.sh). A mirror switch is this one setting
# (--build-arg UBUNTU_MIRROR=..., or the repository variable FV_UBUNTU_MIRROR of base-images.yml); the security
# pocket follows it unless UBUNTU_SECURITY_MIRROR says otherwise. Not part of any content hash.
ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu

# >>> build base: everything from here to "<<< build base", the UBUNTU ARG, scripts/gpu/cuda-13.pins,
# cuda-13-runtime.pins and rust-toolchain.toml are hashed into the fastvideo-rs-runtime:base-build-<hash> tag
# (scripts/ci/base-images.sh). Bump FV_BASE_BUILD_REV to rebuild it on purpose (the toolchain file says `stable`).
#
# Everything a compile stage needs besides the repository's own sources, so builder, hf-fm, oxide, build,
# lab-build, boot-build, serve-build, static-build and cpu-build run no apt-get and download no toolchain:
# build-essential, cmake (audiopus_sys builds libopus), nasm (openh264), clang / libclang (bindgen),
# libssl-dev, git; Rust exactly as rust-toolchain.toml asks (channel, components, targets); CUDA 13.4 nvcc,
# NVRTC (+ dev), tileiras (oxide), cudart / driver / cuRAND dev packages (oxide's bindgen needs cuda.h and curand.h),
# and the dev packages of cuBLAS, CUPTI and cudart with the driver stub that the static link of
# `cuda-static` reads (*_static.a, stubs/libcuda.so). No compile stage links the codec dev libraries (ffmpeg's
# are the shared base's own, ffmpeg-build); none is installed here.
FROM ${UBUNTU} AS base-build
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
ARG FV_BASE_BUILD_REV=1
COPY scripts/gpu/cuda-13.pins scripts/gpu/cuda-13-runtime.pins /etc/fastvideo/
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins && . /etc/fastvideo/cuda-13-runtime.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades \
      build-essential pkg-config libssl-dev clang libclang-dev cmake nasm curl wget ca-certificates git xz-utils \
      "$CUDA_NVCC_PKG" "$CUDA_NVRTC_PKG" "$CUDA_NVRTC_DEV_PKG" "$CUDA_TILEIRAS_PKG" \
      "$(echo "$CUDA_CUDART_PKG" | sed 's/^cuda-cudart-/cuda-cudart-dev-/')" cuda-driver-dev-13-4 libcurand-dev-13-4 \
      "$(echo "$CUDA_CUBLAS_PKG" | sed 's/^libcublas-/libcublas-dev-/')" \
      "$(echo "$CUDA_CUPTI_PKG" | sed 's/^cuda-cupti-/cuda-cupti-dev-/')"
# The static link of `cuda-static` (static-build): the toolkit's archives and driver stub must be there, and the
# compiler's libstdc++.a under a second root (cudarc asks for `static:+whole-archive=stdc++`, which rustc resolves
# from CUDA_TOOLKIT_ROOT_DIR's lib64).
RUN apt-mark hold cuda-nvcc-13-4 cuda-nvrtc-13-4 cuda-nvrtc-dev-13-4 cuda-tileiras-13-4 \
 && L=/usr/local/cuda-13.4/targets/x86_64-linux/lib \
 && for a in cublas_static cublasLt_static cudart_static nvrtc_static nvptxcompiler_static nvrtc-builtins_static culibos cupti_static; do \
      test -f "$L/lib$a.a" || { echo "base-build: no lib$a.a"; exit 1; }; done \
 && test -f "$L/stubs/libcuda.so" \
 && mkdir -p /opt/fv-static-link/lib64 \
 && ln -s "$(c++ -print-file-name=libstdc++.a)" /opt/fv-static-link/lib64/libstdc++.a \
 && test -f /opt/fv-static-link/lib64/libstdc++.a
# Rust: install exactly what rust-toolchain.toml asks for (channel, components,
# targets) in this one layer, then pin later layers to that toolchain. Without
# this, the first `cargo` in a later layer sees a target the toolchain file
# lists but the image lacks (wasm32), syncs `stable` to the newest release and
# fails renaming files that live in a lower overlayfs layer ("Invalid
# cross-device link", os error 18). RUSTUP_TOOLCHAIN stops any later sync;
# RUSTUP_PERMIT_COPY_RENAME makes rustup copy instead of failing if one ever
# happens anyway.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTUP_PERMIT_COPY_RENAME=1
COPY rust-toolchain.toml /etc/fastvideo/rust/rust-toolchain.toml
RUN echo "base-build revision $FV_BASE_BUILD_REV" \
 && curl --proto '=https' --tlsv1.2 -sSf --retry 5 --retry-all-errors --connect-timeout 30 https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain none \
 && cd /etc/fastvideo/rust \
 && { for i in 1 2 3 4 5; do RUSTUP_MAX_RETRIES=8 rustup toolchain install && break; [ "$i" -lt 5 ] || exit 1; sleep $((i * 15)); done; } \
 && rustup default stable \
 && rustc --version && cargo --version && rustup target list --installed
ENV RUSTUP_TOOLCHAIN=stable
ENV CUDARC_CUDA_VERSION=13000 \
    LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
    PATH=/usr/local/cuda-13.4/bin:/usr/local/cargo/bin:$PATH \
    NVCC=/usr/local/cuda-13.4/bin/nvcc \
    CARGO_TARGET_DIR=/target \
    CARGO_PROFILE_RELEASE_LTO=off \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    CARGO_PROFILE_RELEASE_PANIC=unwind
WORKDIR /src
# <<< build base

# The compile stages' name for it (scripts/gpu/docker.sh builds `--target builder`).
FROM base-build AS builder

FROM builder AS hf-fm
RUN mkdir -p /out \
 && cargo install hf-fetch-model --features cli \
 && cp "$(command -v hf-fm)" /out/hf-fm \
 && cp "$(command -v hf-fetch-model)" /out/hf-fetch-model

# Tile-IR NVFP4 GEMM cubins for sm_100 and sm_120, compiled ahead of time
# with no GPU: fv-oxide-aot (crates/fastvideo-oxide-kernels) runs cutile-rs's
# compile-only KernelCompiler, then tileiras. Only the kernel crate and the
# vendored cutile-rs are copied in, so the registry cache keeps this layer
# until one of them changes. cutile's bindgen needs cuda.h and curand.h (base-build has them).
# Any failure fails the image build (build.rs also checks FV_REQUIRE_OXIDE).
FROM builder AS oxide
ENV CUDA_TOOLKIT_PATH=/usr/local/cuda-13.4
COPY third_party/cutile-rs /oxide/third_party/cutile-rs
COPY crates/fastvideo-oxide-kernels /oxide/crates/fastvideo-oxide-kernels
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/oxide-target \
    test -f /oxide/third_party/cutile-rs/Cargo.toml \
 && cd /oxide/crates/fastvideo-oxide-kernels \
 && CARGO_TARGET_DIR=/oxide-target cargo build --release --locked \
 && /oxide-target/release/fv-oxide-aot /out/oxide --sm 100,120 \
 && test -s /out/oxide/manifest.tsv \
 && cat /out/oxide/manifest.tsv

# `docker buildx build --target oxide-out --output type=local,dest=artifacts/oxide`
FROM scratch AS oxide-out
COPY --from=oxide /out/oxide/ /

FROM builder AS build
ARG BUILD_ID=unknown
COPY . /src
COPY --from=oxide /out/oxide /oxide-cubins
ENV FV_OXIDE_CUBIN_DIR=/oxide-cubins \
    FV_REQUIRE_OXIDE=100,120
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/target \
    cargo build --release -p fastvideo-gpucheck --features cuda,cudnn-ref \
 && mkdir -p /out \
 && cp /target/release/fv-gpucheck /out/fv-gpucheck \
 && echo "$BUILD_ID" > /out/fv-gpucheck.build-id

FROM scratch AS binary
COPY --from=build /out/ /

# lab-build: fv-lab (docs/adr/0019-fv-lab.md), the validation driver the runtime image runs on a GPU pod
# (`fv-lab run <tier>`: lab/tiers.toml + lab/cells (+ lab/upstream.toml, which `fv-lab check` reads), calling fv-gpucheck and verify-weights.sh). No CUDA. A tools
# release whose gpucheck set carries out/fv-lab replaces this stage (prebuilt.sh lab-build=…); a release from
# before fv-lab does not, and only this stage compiles (as boot-build did before releases carried fv-boot); nor
# does a stale release (main's FV_PREBUILT_STALE=latest): its fv-lab may refuse this commit's lab/ (ADR-0019 §20).
FROM builder AS lab-build
COPY . /src
# Cache mounts of its own: BuildKit runs this stage beside `build`, and two cargos unpacking into one shared
# registry mount race ("failed to unpack package … .cargo-ok: File exists", run 40088147003).
RUN --mount=type=cache,id=fv-lab-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=fv-lab-target,target=/target \
    cargo build --release --locked -p fastvideo-lab --features cli --bin fv-lab \
 && mkdir -p /out \
 && cp /target/release/fv-lab /out/fv-lab

# ============================================================================
# Runtime images: one shared layer stack (docs/serve/images.md "Layers").
#
#   ubuntu:22.04 (pinned digest)        every image
#   base-os: ca-certificates (+ libssl3) + x264/vpx/dav1d runtime libs (1 layer)
#            + the minimal ffmpeg/ffprobe build below (1 layer; TLS + libsrt)
#   base-cuda: CUDA 13.4 runtime libraries, two stable layers, largest first:
#            cuBLASLt | cuBLAS + NVRTC + cudart (no cuDNN: ADR-0024 step 3d)
#   base-serve-os / base-serve-cuda: base-os / base-cuda + python3 + curl (1 layer: the R2 weights fetcher's
#            runtime, scripts/gpu/r2-fetch.py), for the serve images that fetch weights at boot
#   runtime-base: base-cuda + sshd / rsync / curl + CUPTI + cuDNN (the cudnn-ref reference), for fv-gpucheck
#   ── every base ends here. CI publishes each as
#      fastvideo-rs-runtime:<stage>-<hash> (scripts/ci/base-images.sh, .github/workflows/base-images.yml)
#      and passes them back as named build contexts, so every image below,
#      from any workflow, sits on the SAME layer digests and a host that
#      pulled one image already has ~95 % of the next. Each image stage is
#      FROM <base> + COPY (+ checks): no package manager runs in it.
#   serve-cuda: fv-serve (one layer): THE CUDA image, every preset (no baked
#            config: every launch sends one; owner decision 2026-10-25)
#   serve-cpu: base-os + fv-serve without CUDA
#   runtime (fv-gpucheck, benchmarks): runtime-base + hf-fm
#            + scripts/gpu + oxide + fv-gpucheck
#   serve (`debug` flavour, fastvideo-rs-serve:latest/:sha-…): runtime +
#            fv-serve + every config + deploy/vast/worker.py
#
# Not shipped anywhere (measured in docs/serve/images.md): CUDA headers,
# static libraries, docs, dpkg metadata and the NVIDIA apt keyring;
# tileiras (only the AOT oxide build uses it; its package drags in nvcc,
# libnvvm, libnvjitlink and build-essential); Ubuntu's ffmpeg and its ~190
# shared-library packages; libcudnn_adv (legacy RNN / multi-head attention /
# CTC API) and libcudnn_ext (causal-conv1d / GNN ops) (cuDNN is only in the runtime image, for the
# `cudnn-ref` fv-gpucheck); libnvblas; CUPTI's
# checkpoint / PC-sampling libraries; Python; compilers.
#
# >>> shared base: everything from here to "<<< shared base", the UBUNTU
# ARG, scripts/gpu/cuda-13.pins and cuda-13-runtime.pins are hashed into the base-os / base-cuda image tags
# (scripts/ci/base-images.sh hash). Keep image-specific steps out of it.

# ---- ffmpeg: FFmpeg 4.4 (the release Ubuntu 22.04 ships, so the CLI behaves
# the same), every native component, external libraries limited to what the
# code asks for: libx264 (cpu-test-x264 fallback, LTX I2V conditioning),
# libvpx (VP8 / VP9 for WebRTC peers and WHIP outputs), libdav1d (AV1 input
# decode), NVENC (ffnvcodec: the nv-codec-headers Ubuntu built its ffmpeg
# with, 11.1: driver >= 470), and the stream outputs' transports
# (docs/serve/stream-outputs.md): TLS for rtmps:// / https:// through
# OpenSSL 3 (Ubuntu's shared libssl3, one copy for ffmpeg and ffprobe:
# +5.7 MB installed, +2.3 MB compressed in base-os; linking it statically
# would put it in both binaries. OpenSSL 3 is Apache-2.0, so the build is
# GPLv3: --enable-version3) and srt:// through libsrt, built here from
# source as a static library (its crypto is the same libcrypto; +0.8 MB
# compressed on the ffmpeg layer). Nothing autodetected, so no
# X11/SDL/VA-API/Pulse/... dependencies.
FROM ${UBUNTU} AS ffmpeg-build
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
ARG FFMPEG_VERSION=4.4.5
ARG FFMPEG_SHA256=f9514e0d3515aee5a271283df71636e1d1ff7274b15853bcd84e144be416ab07
# Haivision SRT (MPL-2.0): the v1.5.4 tag archive; Ubuntu's pool carries the
# same file as srt_1.5.4.orig.tar.gz (the fallback).
ARG SRT_VERSION=1.5.4
ARG SRT_SHA256=d0a8b600fe1b4eaaf6277530e3cfc8f15b8ce4035f16af4a5eb5d4b123640cdd
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    sh /dev/shm/fv-apt.sh \
      build-essential pkg-config nasm curl ca-certificates xz-utils cmake \
      libx264-dev libvpx-dev libdav1d-dev zlib1g-dev libffmpeg-nvenc-dev libssl-dev
RUN { curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o /tmp/srt.tar.gz "https://github.com/Haivision/srt/archive/refs/tags/v${SRT_VERSION}.tar.gz" \
        && echo "${SRT_SHA256}  /tmp/srt.tar.gz" | sha256sum -c - ; } \
    || { curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o /tmp/srt.tar.gz "${UBUNTU_MIRROR%/}/pool/universe/s/srt/srt_${SRT_VERSION}.orig.tar.gz" \
        && echo "${SRT_SHA256}  /tmp/srt.tar.gz" | sha256sum -c - ; } \
 && mkdir /tmp/srt && tar -xzf /tmp/srt.tar.gz -C /tmp/srt --strip-components=1 \
 && cmake -S /tmp/srt -B /tmp/srt/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/srt \
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DENABLE_APPS=OFF -DENABLE_ENCRYPTION=ON -DUSE_ENCLIB=openssl-evp \
 && cmake --build /tmp/srt/build -j"$(nproc)" && cmake --install /tmp/srt/build \
 && test -f /opt/srt/lib/libsrt.a && test ! -e /opt/srt/lib/libsrt.so \
 && rm -rf /tmp/srt /tmp/srt.tar.gz
RUN curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o /tmp/ffmpeg.tar.xz "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" \
 && echo "${FFMPEG_SHA256}  /tmp/ffmpeg.tar.xz" | sha256sum -c - \
 && mkdir /tmp/ffmpeg && tar -xJf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg --strip-components=1 \
 && cd /tmp/ffmpeg \
 && PKG_CONFIG_PATH=/opt/srt/lib/pkgconfig ./configure --prefix=/opt/ffmpeg --disable-autodetect --disable-debug \
      --disable-doc --disable-ffplay --pkg-config-flags=--static \
      --disable-shared --enable-static --enable-gpl --enable-version3 --enable-pthreads --enable-zlib \
      --enable-libx264 --enable-libvpx --enable-libdav1d \
      --enable-ffnvcodec --enable-nvenc \
      --enable-openssl --enable-libsrt \
 && make -j"$(nproc)" && make install \
 && strip /opt/ffmpeg/bin/ffmpeg /opt/ffmpeg/bin/ffprobe \
 && mkdir -p /out && cp /opt/ffmpeg/bin/ffmpeg /opt/ffmpeg/bin/ffprobe /out/ \
 && /out/ffmpeg -hide_banner -encoders | grep -E ' (h264_nvenc|libx264|libvpx|libvpx-vp9|aac) ' \
 && /out/ffmpeg -hide_banner -protocols | tr -s ' ' '\n' | grep -E '^(rtmps|srt|tls|https)$' \
 && ldd /out/ffmpeg \
 && ls -l /out/ffmpeg /out/ffprobe \
 && rm -rf /tmp/ffmpeg /tmp/ffmpeg.tar.xz


# ---- CUDA runtime libraries, collected into /out/<layer>/ (copied into
# base-cuda without apt, the keyring or dpkg metadata). Only what fv-serve
# loads: cudarc dlopens libnvrtc, libcublas(+Lt) and (FASTVIDEO_GPU_TRACE only)
# libcupti; plus the CUDA runtime libcudart (CUPTI dlopens it; for anything
# linked against it). No cuDNN (ADR-0024 step 3d: no served path calls it; the
# `cudnn-ref` fv-gpucheck's copy is the cudnn-libs stage, outside the shared
# base). Their DT_NEEDED closure is glibc, libstdc++, libgcc_s and zlib
# (Ubuntu base) and each other; the driver (libcuda) comes from the host.
# base-cuda checks this with ldd. (CUPTI: the cupti-libs stage, outside the shared base.)
FROM ${UBUNTU} AS cuda-libs
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
COPY scripts/gpu/cuda-13.pins scripts/gpu/cuda-13-runtime.pins /etc/fastvideo/
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins && . /etc/fastvideo/cuda-13-runtime.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades "$CUDA_NVRTC_PKG" "$CUDA_CUBLAS_PKG" "$CUDA_CUDART_PKG" \
 && L=/usr/local/cuda-13.4/targets/x86_64-linux/lib \
 && mkdir -p /out/cublaslt /out/cublas-nvrtc \
 && cp -a "$L"/libcublasLt.so.* /out/cublaslt/ \
 && ln -s "$CUDA_CUBLASLT_SONAME" /out/cublaslt/libcublasLt.so \
 && cp -a "$L"/libcublas.so.* "$L"/libnvrtc.so.* "$L"/libnvrtc-builtins.so.* "$L"/libcudart.so.* /out/cublas-nvrtc/ \
 && ln -s "$CUDA_CUBLAS_SONAME" /out/cublas-nvrtc/libcublas.so \
 && ln -s "$CUDA_CUDART_SONAME" /out/cublas-nvrtc/libcudart.so \
 && ln -s "$CUDA_NVRTC_SONAME" /out/cublas-nvrtc/libnvrtc.so \
 && ls -la /out/* \
 && du -sh /out/*

# ---- base-os: what every runtime image (CUDA or not) runs on.
FROM ${UBUNTU} AS base-os
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
# libssl3: ffmpeg's TLS (https:// inputs), shared by ffmpeg and ffprobe.
# ca-certificates: the trust store fv-serve verifies RTMPS servers against
# (its own rustls TLS relay; ffmpeg publishes plain RTMP to it on loopback,
# docs/serve/stream-outputs.md "RTMPS TLS").
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    sh /dev/shm/fv-apt.sh ca-certificates libssl3 libx264-163 libvpx7 libdav1d5 \
 && mkdir -p /fvstate /var/log
COPY --from=ffmpeg-build /out/ffmpeg /out/ffprobe /usr/local/bin/
# Every shared library resolves (the ldd audit), and the stream outputs'
# protocols (rtmps, srt) and encoders (libvpx-vp9) are there.
RUN for f in /usr/local/bin/ffmpeg /usr/local/bin/ffprobe; do \
      if ldd "$f" | grep 'not found'; then echo "unresolved dependency of $f"; exit 1; fi; \
    done \
 && test -s /etc/ssl/certs/ca-certificates.crt \
 && ffmpeg -hide_banner -protocols | tr -s ' ' '\n' | grep -qx rtmps \
 && ffmpeg -hide_banner -protocols | tr -s ' ' '\n' | grep -qx srt \
 && ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=64x48:r=24:d=0.1 -c:v libvpx -f ivf -y /dev/null \
 && ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=64x48:r=24:d=0.1 -c:v libvpx-vp9 -deadline realtime -f ivf -y /dev/null \
 && ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=64x48:r=24:d=0.1 -f lavfi -i sine=d=0.1 \
      -c:v libx264 -pix_fmt yuv420p -c:a aac -movflags +faststart -y /tmp/t.mp4 \
 && ffprobe -v error -show_entries stream=codec_name -of csv=p=0 /tmp/t.mp4 | grep -qx h264 \
 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q ' h264_nvenc ' \
 && rm /tmp/t.mp4
ENV FV_STATE_DIR=/fvstate \
    RUST_LOG=info
LABEL org.opencontainers.image.source="https://github.com/zaitrarrio/fastvideo-rs" \
      org.opencontainers.image.licenses="Apache-2.0"
WORKDIR /opt/fastvideo-rs

# ---- base-cuda: base-os + the CUDA 13.4 runtime libraries (not CUPTI, which
# only the runtime image adds). The pins file stays for provenance and
# scripts/gpu/remote.sh.
FROM base-os AS base-cuda
COPY --from=cuda-libs /out/cublaslt/ /usr/local/cuda-13.4/lib64/
COPY --from=cuda-libs /out/cublas-nvrtc/ /usr/local/cuda-13.4/lib64/
COPY scripts/gpu/cuda-13.pins scripts/gpu/cuda-13-runtime.pins /etc/fastvideo/
# /usr/local/cuda and targets/x86_64-linux/lib: the paths of NVIDIA's apt
# layout, which older scripts and boxes look in (symlinks, no data).
RUN echo /usr/local/cuda-13.4/lib64 > /etc/ld.so.conf.d/fastvideo-nvidia.conf \
 && ln -s cuda-13.4 /usr/local/cuda \
 && mkdir -p /usr/local/cuda-13.4/targets/x86_64-linux \
 && ln -s ../../lib64 /usr/local/cuda-13.4/targets/x86_64-linux/lib \
 && ldconfig \
 && ldconfig -p | grep -E 'libnvrtc\.so|libcublasLt\.so|libcublas\.so|libcudart\.so' \
 && for n in libnvrtc.so libcublas.so libcublasLt.so libcudart.so; do \
      ldconfig -p | grep -qE "^[[:space:]]+$n " || { echo "missing $n"; exit 1; }; \
    done \
 && ! ldconfig -p | grep -q libcudnn \
 && for f in /usr/local/cuda-13.4/lib64/*.so.*; do \
      if ldd "$f" | grep 'not found'; then echo "unresolved dependency of $f"; exit 1; fi; \
    done
# The NVIDIA container runtime injects the driver (libcuda, and libnvidia-encode
# for NVENC through the `video` capability) when these are set.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
# <<< shared base

# >>> serve base: everything from here to "<<< serve base", the shared base section above, the UBUNTU ARG,
# scripts/gpu/cuda-13.pins and cuda-13-runtime.pins are hashed into the fastvideo-rs-runtime:base-serve-os-<hash> and
# :base-serve-cuda-<hash> tags (scripts/ci/base-images.sh).
#
# What the serve images that fetch weights at boot add to base-os / base-cuda (weights_source r2,
# docs/ops/r2-weights.md §4): python3 and curl, for scripts/gpu/r2-fetch.py, so a boot neither runs apt-get (up to
# ~70 s on a slow mirror, docs/ops/r2-bench-2026-10-12.md finding 3) nor downloads python. A thin layer of its own and
# not part of base-os / base-cuda: the cpu image (no weights) and fv-gpucheck's runtime image (Python-free by
# design, its CI smoke fails on a python3) go without it.
FROM base-os AS base-serve-os
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    sh /dev/shm/fv-apt.sh python3 curl

FROM base-cuda AS base-serve-cuda
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    sh /dev/shm/fv-apt.sh python3 curl
# <<< serve base

# >>> runtime base: everything from here to "<<< runtime base", the shared base section above, the UBUNTU ARG,
# scripts/gpu/cuda-13.pins and cuda-13-runtime.pins are hashed into the fastvideo-rs-runtime:runtime-base-<hash> tag
# (scripts/ci/base-images.sh).
#
# ---- CUPTI (runtime image only), from its own small package, so building the
# runtime on a published base-cuda does not fetch the CUDA library packages.
# libcupti + the nvperf libraries it dlopens for the profiling APIs; not the
# static libraries, libcheckpoint or libpcsamplingutil.
FROM ${UBUNTU} AS cupti-libs
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
COPY scripts/gpu/cuda-13.pins /etc/fastvideo/cuda-13.pins
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades "$CUDA_CUPTI_PKG" \
 && L=/usr/local/cuda-13.4/targets/x86_64-linux/lib \
 && mkdir -p /out \
 && cp -a "$L"/libcupti.so* "$L"/libnvperf_host.so "$L"/libnvperf_target.so /out/ \
 && ls -la /out

# ---- cuDNN (runtime image only: the `cudnn-ref` fv-gpucheck's reference, ADR-0024 step 3d; no served image
# carries it), collected as two layers like base-cuda used to: the precompiled engines (largest), then the core
# and the graph / ops / cnn / heuristic / runtime-compiled / tensor-IR libraries it dlopens. Outside the shared
# base: the pin stays in cuda-13.pins for fv-gpucheck's pods (scripts/gpu/remote.sh, runpod.sh, fv-lab).
FROM ${UBUNTU} AS cudnn-libs
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
COPY scripts/gpu/cuda-13.pins /etc/fastvideo/cuda-13.pins
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades "$CUDA_CUDNN_PKG" \
 && G=/usr/lib/x86_64-linux-gnu \
 && mkdir -p /out/cudnn-engines /out/cudnn \
 && cp -a "$G"/libcudnn_engines_precompiled.so.* /out/cudnn-engines/ \
 && for l in libcudnn libcudnn_graph libcudnn_ops libcudnn_cnn libcudnn_heuristic \
             libcudnn_engines_runtime_compiled libcudnn_engines_tensor_ir; do \
      cp -a "$G/$l".so.* /out/cudnn/; \
    done \
 && ln -s "$CUDA_CUDNN_SONAME" /out/cudnn/libcudnn.so \
 && ls -la /out/* \
 && du -sh /out/*

# ---- runtime-base: what fv-gpucheck's runtime image (and the debug serve image on it) stands on:
# base-cuda + thin layers, most stable first. scripts/gpu/remote.sh needs ssh/rsync (Vast boxes), curl
# (fetch-baseline); `ldd`, tar and gzip come with Ubuntu. No Python, no PyTorch, no toolkit: hosts boot quickly.
FROM base-cuda AS runtime-base
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    sh /dev/shm/fv-apt.sh openssh-server rsync curl \
 && mkdir -p /run/sshd
# CUPTI for FASTVIDEO_GPU_TRACE (cudarc `cupti`, loaded lazily; fv-serve's
# variant images go without it).
COPY --from=cupti-libs /out/ /usr/local/cuda-13.4/lib64/
# cuDNN for the `cudnn-ref` fv-gpucheck (the reference of its compare rows); cudarc dlopens libcudnn, which
# dlopens its graph / ops / cnn / heuristic / engine libraries.
COPY --from=cudnn-libs /out/cudnn-engines/ /usr/lib/x86_64-linux-gnu/
COPY --from=cudnn-libs /out/cudnn/ /usr/lib/x86_64-linux-gnu/
RUN ldconfig && ldconfig -p | grep -q 'libcupti\.so\.13 ' && ldconfig -p | grep -q 'libcudnn\.so\.9 ' \
 && for f in /usr/lib/x86_64-linux-gnu/libcudnn*.so.*; do \
      if ldd "$f" | grep 'not found'; then echo "unresolved dependency of $f"; exit 1; fi; \
    done
# <<< runtime base

# ---- runtime: what a GPU box runs for fv-gpucheck, benchmarks and remote
# debugging (ghcr.io/zaitrarrio/fastvideo-rs-runtime): runtime-base + the tools and binaries below, thin
# layers. No Python, no PyTorch, no toolkit: hosts boot quickly. NVENC needs the driver's `video`
# capability (base-cuda sets it).
FROM runtime-base AS runtime
COPY --from=hf-fm /out/hf-fm /out/hf-fetch-model /usr/local/bin/
COPY scripts/gpu /opt/fastvideo-rs/scripts/gpu
# Provenance only: the cubins are already embedded in fv-gpucheck.
COPY --from=oxide /out/oxide /opt/fastvideo-rs/oxide
COPY --from=binary /fv-gpucheck /fv-gpucheck.build-id /opt/fastvideo-rs/target/release/
# fv-lab and the run plan it reads (fv-lab finds lab/ above its binary: /opt/fastvideo-rs/lab).
COPY lab/tiers.toml /opt/fastvideo-rs/lab/tiers.toml
COPY lab/cells /opt/fastvideo-rs/lab/cells
# The oracle's upstream stacks (`fv-lab oracle`, ADR-0019 §19): `fv-lab check` validates them against the cells.
COPY lab/upstream.toml /opt/fastvideo-rs/lab/upstream.toml
COPY --from=lab-build /out/fv-lab /opt/fastvideo-rs/target/release/
LABEL org.opencontainers.image.description="fastvideo-rs cudarc GPU validation runtime (fv-gpucheck + fv-lab + CUDA runtime + hf-fm)"
WORKDIR /opt/fastvideo-rs

# ---- serve: fv-serve on the runtime image (docs/serve/design.md §6.1, WP-16) --
# serve-build compiles fv-serve with the CUDA backend and outbound HTTP (the
# Runpod queue worker, D1, R2) on top of the `build` stage, sharing its
# cargo caches. FV_SERVE_FEATURES never includes `encoders` (OpenH264 is a
# CPU-only test backend and is not shipped, design §0 decision 1).
FROM build AS serve-build
ARG FV_SERVE_FEATURES=cuda,http-client
# Build identity for `fv-serve --version` and /health (crates/fastvideo-serve/
# build.rs; .git is not in the context). CI passes the commit sha and time.
ARG BUILD_ID=unknown
ARG FV_GIT_SHA=unknown
ARG FV_BUILD_TIME=
# The Reactor adapter (a default feature) encodes Opus: audiopus_sys builds
# libopus statically with CMake (base-build has it).
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/target \
    cargo build --release -p fastvideo-serve --features "$FV_SERVE_FEATURES" \
 && mkdir -p /out \
 && cp /target/release/fv-serve /out/fv-serve \
 && echo "$FV_SERVE_FEATURES" > /out/fv-serve.features \
 && if readelf -d /out/fv-serve | grep -q libcudnn; then echo "serve-build: fv-serve needs libcudnn (ADR-0024 step 3d)"; exit 1; fi

# static-build: the statically linked CUDA fv-serve (ADR-0024 step 4; owner decision 2026-11-24: shipped beside the
# dynamically linked one). cudarc `static-linking` through fastvideo-serve's `cuda-static` feature: cuBLAS, cuBLASLt,
# cudart, NVRTC (+ nvptxcompiler, builtins) and CUPTI from the toolkit's `*_static.a` (the -dev packages of the
# pinned versions; the licence allows redistributing them unmodified), no cuDNN (ADR-0024 step 3d: no served path
# calls it), libcuda from the driver stub at link time and the host's at run time. The stage checks the binary's
# DT_NEEDED is libc-class libraries and libcuda.so.1 only.
FROM build AS static-build
ARG FV_SERVE_STATIC_FEATURES=cuda-static,http-client
ARG BUILD_ID=unknown
ARG FV_GIT_SHA=unknown
ARG FV_BUILD_TIME=
# The toolkit's static archives (the -dev packages of the pinned versions), the driver stub and the libstdc++.a root
# /opt/fv-static-link come with base-build, which checks them.
# cudarc's static build searches the roots named by CUDA_HOME / CUDA_PATH / CUDA_ROOT / CUDA_TOOLKIT_ROOT_DIR (lib64,
# lib64/stubs for the driver stub, ...) and asks for `static:+whole-archive=stdc++`, which rustc resolves from that
# same list when it builds cudarc's rlib: a second root whose lib64 links the compiler's libstdc++.a.
ENV CUDA_ROOT=/usr/local/cuda-13.4 \
    CUDA_TOOLKIT_ROOT_DIR=/opt/fv-static-link
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/target \
    cargo build --release -p fastvideo-serve --features "$FV_SERVE_STATIC_FEATURES" \
 && mkdir -p /out \
 && cp /target/release/fv-serve /out/fv-serve \
 && echo "$FV_SERVE_STATIC_FEATURES" > /out/fv-serve.features \
 && needed="$(readelf -d /out/fv-serve | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')" \
 && echo "$needed" \
 && if echo "$needed" | grep -vE '^(libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libutil\.so\.1|libgcc_s\.so\.1|ld-linux-x86-64\.so\.2|libcuda\.so\.1)$'; then \
      echo "static-build: fv-serve needs a shared library besides libc-class ones and libcuda.so.1"; exit 1; fi \
 && mkdir -p /out/driver-stub \
 && cp /usr/local/cuda-13.4/targets/x86_64-linux/lib/stubs/libcuda.so /out/driver-stub/libcuda.so.1 \
 && ls -la /out/fv-serve /out/driver-stub

# boot-build: fv-boot (docs/adr/0014-fv-boot.md), the serve images' entrypoint. No CUDA: one binary for the CUDA and
# cpu images. Its own stage, so a tools release that carries it replaces only this (prebuilt.sh boot-build=…), and
# one from before fv-boot leaves this stage compiling it while serve-build / cpu-build stay prebuilt.
FROM builder AS boot-build
COPY . /src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/target \
    cargo build --release -p fastvideo-deploy --features boot --bin fv-boot \
 && mkdir -p /out \
 && cp /target/release/fv-boot /out/fv-boot


# serve: the `debug` flavour (ghcr.io/zaitrarrio/fastvideo-rs-serve:latest /
# :sha-…; the legacy all-in-one tags): the runtime image (ssh, rsync,
# fv-gpucheck, scripts, CUPTI) + fv-serve + every config + the Vast worker.
# What Vast instances, CloudRift/GCP workers and profiling pods run, always
# with an explicit `--config /etc/fv/<file>` (fv-boot refuses a boot without a
# config; no FV_CONFIG default); Runpod pods and serverless workers run the
# serve-cuda image below. It adds only
# its top layers to the shared stack (docs/serve/images.md).
# Ports: 8000/http. The ICE ports of design §6.1 (70000/tcp, 70010/udp) are
# symmetric platform requests above 65535, so they are published by the
# deploy scripts, not EXPOSEd.
FROM runtime AS serve
COPY configs/serve /etc/fv
COPY deploy/vast/worker.py /opt/fastvideo-rs/deploy/vast/worker.py
COPY --from=serve-build /out/fv-serve /out/fv-serve.features /opt/fastvideo-rs/bin/
COPY --from=boot-build /out/fv-boot /opt/fastvideo-rs/bin/
LABEL org.opencontainers.image.description="fv-serve: FastVideo, MiniMax, fal and LTX APIs over the fastvideo-rs CUDA engines"
EXPOSE 8000
# fv-boot (docs/adr/0014-fv-boot.md): the boot sequence, then exec fv-serve with the same arguments
# (`--version`, `--help` and `--print-config` go straight to fv-serve).
ENTRYPOINT ["/opt/fastvideo-rs/bin/fv-boot"]

# >>> llama-server: everything from here to "<<< llama-server", the UBUNTU ARG,
# scripts/gpu/cuda-13.pins and cuda-13-runtime.pins are hashed into the
# fastvideo-rs-runtime:llama-server-<hash> tag (scripts/ci/base-images.sh), so
# CI compiles it once per llama.cpp pin and every later build reuses it.
#
# llama.cpp's llama-server, the prompt upsampler's sidecar (a local
# Qwen3-4B-Instruct GGUF on the serve GPU, docs/serve/upsampler-local.md).
# Pinned release tag + commit, built with the image's CUDA 13.4 (nvcc, cuBLAS,
# cudart from the pins) for sm_80/90/100/120. Static llama/ggml libraries, so
# the binary's DT_NEEDED is glibc, libstdc++, libgcc_s, OpenSSL 3 (Ubuntu's
# libssl3, already in the base through ca-certificates: llama-server downloads
# https image_url parts for the vision model itself) and the CUDA runtime
# libraries base-cuda already ships (libcudart, libcublas, libcublasLt). No
# libcuda link (GGML_CUDA_NO_VMM: the driver comes from the host and cudart
# loads it), no OpenMP (libgomp is not in the image), no curl, no NCCL, no web
# UI (no download at build time), portable CPU code (AVX2, no -march=native).
# The multimodal library (mtmd: Qwen3-VL's vision projector, --mmproj) is
# linked in. The output stage holds the stripped binary only.
FROM ${UBUNTU} AS llama-build
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
ARG LLAMA_CPP_TAG=b11195
ARG LLAMA_CPP_COMMIT=d834d44e643681f7b046a22d357335f6f4ff6107
ARG LLAMA_CUDA_ARCHS="80-real;90-real;100-real;120a-real"
COPY scripts/gpu/cuda-13.pins scripts/gpu/cuda-13-runtime.pins /etc/fastvideo/
# CMake 3.31.6 from PyPI (hash-pinned): CUDA 13 and the 120a architecture
# want a newer CMake than Ubuntu 22.04's 3.22.
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins && . /etc/fastvideo/cuda-13-runtime.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades \
      build-essential git ca-certificates wget python3-pip libssl-dev \
      "$CUDA_NVCC_PKG" "$(echo "$CUDA_CUDART_PKG" | sed 's/^cuda-cudart-/cuda-cudart-dev-/')" \
      "$CUDA_CUBLAS_PKG" "$(echo "$CUDA_CUBLAS_PKG" | sed 's/^libcublas-/libcublas-dev-/')" \
 && printf '%s\n' 'cmake==3.31.6 \' \
      '  --hash=sha256:1c8b05df0602365da91ee6a3336fe57525b137706c4ab5675498f662ae1dbcec \' \
      '  --hash=sha256:2297e9591307d9c61e557efe737bcf4d7c13a30f1f860732f684a204fee24dca' > /tmp/cmake.req \
 && pip3 install --no-cache-dir --retries 8 --timeout 60 --require-hashes -r /tmp/cmake.req \
 && cmake --version
RUN { for i in 1 2 3 4 5; do git clone --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp /src/llama.cpp && break; [ "$i" -lt 5 ] || exit 1; rm -rf /src/llama.cpp; sleep $((i * 10)); done; } \
 && test "$(git -C /src/llama.cpp rev-parse HEAD)" = "$LLAMA_CPP_COMMIT" \
 && cd /src/llama.cpp \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.4 \
      -DCMAKE_CUDA_ARCHITECTURES="$LLAMA_CUDA_ARCHS" \
      -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NCCL=OFF \
      -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF \
      -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER="${LLAMA_CPP_TAG#b}" \
 && cmake --build build --target llama-server -j"$(nproc)" \
 && mkdir -p /out \
 && strip -o /out/llama-server build/bin/llama-server \
 && printf 'llama.cpp %s %s\ncuda archs %s\n' "$LLAMA_CPP_TAG" "$LLAMA_CPP_COMMIT" "$LLAMA_CUDA_ARCHS" > /out/llama-server.version \
 && readelf -d /out/llama-server | grep NEEDED \
 && ! readelf -d /out/llama-server | grep -E 'NEEDED.*(libcuda\.so|libgomp|libcurl|libnccl)' \
 && ls -la /out && rm -rf /src/llama.cpp/build

FROM scratch AS llama-server
COPY --from=llama-build /out/ /
# <<< llama-server

# >>> llama-server-static: everything from here to "<<< llama-server-static", the UBUNTU ARG,
# scripts/gpu/cuda-13.pins and cuda-13-runtime.pins are hashed into the
# fastvideo-rs-runtime:llama-server-static-<hash> tag (scripts/ci/base-images.sh).
#
# The same llama.cpp pin and flags as llama-server above, linked for base-os (ADR-0024 step 4; owner decision
# 2026-12-01, "build the llama-server statically"): the serve-cuda-static image carries no CUDA library, so the
# sidecar's cudart, cuBLAS and cuBLASLt come from the toolkit's static archives (libcudart_static.a,
# libcublas_static.a, libcublasLt_static.a, libculibos.a: the -dev packages the dynamic stage already installs).
# llama.cpp's GGML_STATIC=ON picks them (ggml-cuda links CUDA::cudart_static / cublas_static / cublasLt_static) and
# prefers .a files when it finds libraries (static OpenSSL from libssl-dev), but it also adds a global `-static`
# link option, which makes a fully static executable: glibc's static dlopen cannot load the host's libcuda.so.1,
# and the binary must load the driver. The stage removes that one line from the pinned source (checked: exactly one
# match) so the executable stays dynamic against glibc only. libstdc++ and libgcc are linked statically (base-os is
# not promised to carry them). No libcuda link (GGML_CUDA_NO_VMM: cudart's static runtime dlopens the host driver),
# no OpenMP, no curl, no NCCL, no web UI, portable CPU code. The assertion at the end is a whitelist: every
# DT_NEEDED entry is a libc-class library; libssl.so.3 / libcrypto.so.3 would also pass (base-os ships libssl3) but
# the static archives are preferred, so none is expected.
FROM ${UBUNTU} AS llama-build-static
ARG UBUNTU_MIRROR
ARG UBUNTU_SECURITY_MIRROR
ARG LLAMA_CPP_TAG=b11195
ARG LLAMA_CPP_COMMIT=d834d44e643681f7b046a22d357335f6f4ff6107
ARG LLAMA_CUDA_ARCHS="80-real;90-real;100-real;120a-real"
COPY scripts/gpu/cuda-13.pins scripts/gpu/cuda-13-runtime.pins /etc/fastvideo/
RUN --mount=type=bind,source=scripts/ci/fv-apt.sh,target=/dev/shm/fv-apt.sh \
    . /etc/fastvideo/cuda-13.pins && . /etc/fastvideo/cuda-13-runtime.pins \
 && sh /dev/shm/fv-apt.sh --cuda --allow-downgrades \
      build-essential git ca-certificates wget python3-pip libssl-dev \
      "$CUDA_NVCC_PKG" "$(echo "$CUDA_CUDART_PKG" | sed 's/^cuda-cudart-/cuda-cudart-dev-/')" \
      "$CUDA_CUBLAS_PKG" "$(echo "$CUDA_CUBLAS_PKG" | sed 's/^libcublas-/libcublas-dev-/')" \
 && printf '%s\n' 'cmake==3.31.6 \' \
      '  --hash=sha256:1c8b05df0602365da91ee6a3336fe57525b137706c4ab5675498f662ae1dbcec \' \
      '  --hash=sha256:2297e9591307d9c61e557efe737bcf4d7c13a30f1f860732f684a204fee24dca' > /tmp/cmake.req \
 && pip3 install --no-cache-dir --retries 8 --timeout 60 --require-hashes -r /tmp/cmake.req \
 && cmake --version \
 && for a in cudart_static cublas_static cublasLt_static culibos; do \
      ls /usr/local/cuda-13.4/lib64/lib$a.a /usr/local/cuda-13.4/targets/x86_64-linux/lib/lib$a.a 2>/dev/null | grep -m1 . \
        || { echo "llama-build-static: no lib$a.a in the toolkit"; exit 1; }; done \
 && ls /usr/lib/x86_64-linux-gnu/libssl.a /usr/lib/x86_64-linux-gnu/libcrypto.a
RUN { for i in 1 2 3 4 5; do git clone --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp /src/llama.cpp && break; [ "$i" -lt 5 ] || exit 1; rm -rf /src/llama.cpp; sleep $((i * 10)); done; } \
 && test "$(git -C /src/llama.cpp rev-parse HEAD)" = "$LLAMA_CPP_COMMIT" \
 && cd /src/llama.cpp \
 && test "$(grep -c '^ *add_link_options(-static)$' ggml/src/CMakeLists.txt)" = 1 \
 && sed -i '/^ *add_link_options(-static)$/d' ggml/src/CMakeLists.txt \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.4 \
      -DCMAKE_CUDA_ARCHITECTURES="$LLAMA_CUDA_ARCHS" \
      -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
      -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=ON -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NCCL=OFF \
      -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF \
      -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_NUMBER="${LLAMA_CPP_TAG#b}" \
 && cmake --build build --target llama-server -j"$(nproc)" \
 && mkdir -p /out \
 && strip -o /out/llama-server build/bin/llama-server \
 && printf 'llama.cpp %s %s (static CUDA runtime, cuBLAS, cuBLASLt)\ncuda archs %s\n' "$LLAMA_CPP_TAG" "$LLAMA_CPP_COMMIT" "$LLAMA_CUDA_ARCHS" > /out/llama-server.version \
 && echo "DT_NEEDED of the static llama-server:" && readelf -d /out/llama-server | grep NEEDED \
 && ! readelf -d /out/llama-server | grep NEEDED | grep -vE '\[(libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libutil\.so\.1|libssl\.so\.3|libcrypto\.so\.3|ld-linux-x86-64\.so\.2)\]' \
 && ! readelf -d /out/llama-server | grep -E 'NEEDED.*(libcudart|libcublas|libcuda|libcudnn|libnvrtc|libgomp|libcurl|libnccl|libstdc\+\+|libgcc_s)' \
 && ls -la /out && rm -rf /src/llama.cpp/build

FROM scratch AS llama-server-static
COPY --from=llama-build-static /out/ /
# <<< llama-server-static

# ---- serve-cuda: THE CUDA serve image (one image for every preset; owner decision 2026-10-25,
# docs/adr/0011-deploy-section.md): the CUDA fv-serve (serve-build above) on base-serve-cuda (base-cuda + python3 + curl). It bakes no worker config:
# every launch sends one (FV_WORKER_TOML_B64, or FV_WORKER_CONFIG naming /etc/fv/runpod-fake.toml, the fake-engine
# config CI's no-GPU smoke check boots), and fv-boot refuses to boot without one. deploy/deploy.toml [[images]] cuda;
# control/gen-configs.mjs --check holds this stage to it.
FROM base-serve-cuda AS serve-cuda
# weights_source r2 (docs/ops/r2-weights.md §4): python3 + curl (base-serve-cuda) and the fetcher in the image, so a
# boot neither runs apt-get (up to ~70 s on a slow mirror, docs/ops/r2-bench-2026-10-12.md finding 3) nor downloads
# r2-fetch.py; the boot uses this copy only when its SHA-256 is the one fv-control pins (R2_FETCH_SHA256), else
# fetches fv-control's.
COPY scripts/gpu/r2-fetch.py /opt/fastvideo-rs/bin/r2-fetch.py
# The prompt upsampler's local sidecar (docs/serve/upsampler-local.md): llama-server (the llama-server stage above,
# or its published fastvideo-rs-runtime:llama-server-<hash> image) and its launcher, which fv-boot (and fv-control's
# legacy shell boots, until every image carries fv-boot) run when FV_UPSAMPLER_LOCAL=1. Its libraries must all resolve from base-cuda (no libcuda: the host's).
COPY --from=llama-server /llama-server /llama-server.version /opt/fastvideo-rs/bin/
COPY deploy/runpod/fv-upsampler.sh /opt/fastvideo-rs/bin/fv-upsampler
RUN if ldd /opt/fastvideo-rs/bin/llama-server | grep 'not found'; then echo "llama-server: unresolved libraries"; exit 1; fi \
 && cat /opt/fastvideo-rs/bin/llama-server.version
COPY --from=serve-build /out/fv-serve /out/fv-serve.features /opt/fastvideo-rs/bin/
COPY --from=boot-build /out/fv-boot /opt/fastvideo-rs/bin/
COPY configs/serve/runpod-fake.toml /etc/fv/
ENV FV_VARIANT=cuda
LABEL org.opencontainers.image.description="fv-serve cuda: every preset, the worker config sent at boot (FV_WORKER_TOML_B64 / FV_WORKER_CONFIG)"
EXPOSE 8000
# fv-boot (docs/adr/0014-fv-boot.md; it replaced deploy/runpod/fv-entry.sh): driver check, config, weights plan,
# the upsampler sidecar, then exec fv-serve with the entrypoint's arguments.
ENTRYPOINT ["/opt/fastvideo-rs/bin/fv-boot"]


# ---- serve-cuda-static: the statically linked CUDA serve image (ADR-0024 step 4; owner decision 2026-11-24): the
# static-build fv-serve on base-serve-os (base-os + python3 + curl): no CUDA layer, the end state of ADR-0024 step 4 (the host's driver is
# the only CUDA library it needs). ADR-0024 step 3d removed cuDNN; the llama-server sidecar was what kept it on
# base-cuda until the owner's 2026-12-01 decision "build the llama-server statically" (llama-server-static above).
# Otherwise serve-cuda's twin: the same sidecar (the static build), the same boot-time config contract, FV_VARIANT=cuda-static. No preset names it (a launch picks it by
# image tag), and it serves no rented capacity before NVIDIA's written confirmation (ADR-0024 D4).
FROM base-serve-os AS serve-cuda-static
COPY scripts/gpu/r2-fetch.py /opt/fastvideo-rs/bin/r2-fetch.py
COPY --from=llama-server-static /llama-server /llama-server.version /opt/fastvideo-rs/bin/
COPY deploy/runpod/fv-upsampler.sh /opt/fastvideo-rs/bin/fv-upsampler
# Its DT_NEEDED is libc-class only (llama-build-static asserts it), so it resolves on base-os.
RUN if ldd /opt/fastvideo-rs/bin/llama-server | grep 'not found'; then echo "llama-server: unresolved libraries"; exit 1; fi \
 && cat /opt/fastvideo-rs/bin/llama-server.version
COPY --from=static-build /out/fv-serve /out/fv-serve.features /opt/fastvideo-rs/bin/
# The static binary names libcuda.so.1 in its DT_NEEDED (the dynamic one dlopens it), so it cannot start on a host
# without the driver. The toolkit's driver stub, off the loader's path: only CI's no-GPU smoke check points
# LD_LIBRARY_PATH at it (ci-images.sh smoke); on a GPU host the real libcuda.so.1 is on the default path. It is part
# of the stage's /out, so the prebuilt serve-cuda-static set (release-artifacts-pod.sh) carries it too: with prebuilt
# tools this stage is a build context of that set, which has no toolkit (serve-image run 45525120232).
COPY --from=static-build /out/driver-stub/libcuda.so.1 /opt/fastvideo-rs/lib/driver-stub/libcuda.so.1
COPY --from=boot-build /out/fv-boot /opt/fastvideo-rs/bin/
COPY configs/serve/runpod-fake.toml /etc/fv/
# base-cuda sets these; base-os / base-serve-os do not: the NVIDIA container runtime injects the driver (libcuda, libnvidia-encode)
# only when they are set.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
ENV FV_VARIANT=cuda-static
LABEL org.opencontainers.image.description="fv-serve cuda-static: static cuBLAS / cuBLASLt / cudart / NVRTC / CUPTI, no cuDNN, the worker config sent at boot (FV_WORKER_TOML_B64 / FV_WORKER_CONFIG)"
EXPOSE 8000
ENTRYPOINT ["/opt/fastvideo-rs/bin/fv-boot"]


# ---- cpu: CPU only. fv-serve without `cuda` (no CUDA libraries at all) on
# base-os, with the fake engine: fv-control's fake-engine CPU workers
# (tiny-cpu) and tests. (It replaced the retired gateway image,
# docs/serve/edge-control-plane.md §9 stage 4.)
FROM build AS cpu-build
ARG FV_CPU_FEATURES=http-client
ARG BUILD_ID=unknown
ARG FV_GIT_SHA=unknown
ARG FV_BUILD_TIME=
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/target \
    cargo build --release -p fastvideo-serve --features "$FV_CPU_FEATURES" \
 && mkdir -p /out \
 && cp /target/release/fv-serve /out/fv-serve \
 && echo "$FV_CPU_FEATURES" > /out/fv-serve.features


FROM base-os AS serve-cpu
COPY --from=cpu-build /out/fv-serve /out/fv-serve.features /opt/fastvideo-rs/bin/
COPY --from=boot-build /out/fv-boot /opt/fastvideo-rs/bin/
# No baked config either: fv-control's fake-engine workers send theirs; CI's smoke check names the fake one.
COPY configs/serve/runpod-fake.toml /etc/fv/
ENV FV_VARIANT=cpu
LABEL org.opencontainers.image.description="fv-serve cpu: fake engine, CPU only (worker config sent at boot)"
EXPOSE 8000
ENTRYPOINT ["/opt/fastvideo-rs/bin/fv-boot"]
