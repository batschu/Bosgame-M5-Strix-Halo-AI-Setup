#!/usr/bin/env bash
# Verified lossless ROCm 7.1 environment defaults for AMD Ryzen AI Max+ 395 (Radeon 8060S / gfx1151).
# Usage: source scripts/rocm-perf-env.sh

# Mandatory on Ubuntu 26.04 + torch 2.13.0+rocm7.1 to avoid HSA segfaults on gfx1151
export LD_PRELOAD="${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1}"

export MIOPEN_FIND_MODE=FAST
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torch_inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.triton/cache}"

# Keep TunableOp OFF globally! Enabling it inside HIP/CUDA-graph pipelines (e.g. Fish Audio Drama 3)
# raises "Hip error: operation not permitted when stream is capturing (900)" in hipblaslt.
# Enable PYTORCH_TUNABLEOP_ENABLED=1 per-worker ONLY for non-graph pipelines (Qwen-Image, Hunyuan3D-2):
#   PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 \
#   PYTORCH_TUNABLEOP_FILENAME="$HOME/.cache/tunableop/bosgame_m5_gfx1151.csv" python worker.py
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-0}"
export PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING:-0}"
export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-$HOME/.cache/tunableop/bosgame_m5_gfx1151.csv}"
