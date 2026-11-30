# AMD Ryzen AI Max+ 395 (128 GB / Radeon 8060S) — 107 GiB Unified GPU + ROCm 7.1 + Local Voice Stack

Turn any 128 GB **AMD Ryzen AI Max+ 395** (Strix Halo / Radeon 8060S) mini-PC or laptop — tested on a **Bosgame M5** — into a quiet, low-power local AI machine with **~107 GiB of unlocked GPU-addressable unified memory**, **PyTorch + ROCm 7.1**, and an always-on **offline STT + TTS voice stack** (`< 4 GB RAM`, zero VRAM footprint).

> **Lab note:** Verified on Ubuntu 26.04.1 LTS (kernel 7.0) with PyTorch `2.13.0+rocm7.1` (`HIP 7.1.52802`) running live local multimodal pipelines (Qwen-Image, Hunyuan3D-2) alongside CPU-resident Faster-Whisper Large-v3-Turbo & Piper neural TTS. Full write-up at **[batschu.com/recipes/bosgame-m5-strix-halo/](https://batschu.com/recipes/bosgame-m5-strix-halo/)**.

---

## Hardware & Software Stack

| Component | Spec |
|---|---|
| Machine | **Bosgame M5** (or any AMD Ryzen AI Max+ 395 / Strix Halo mini-PC or laptop with 128 GB RAM) |
| APU / GPU | AMD Ryzen AI Max+ 395 w/ **Radeon 8060S** (`gfx1151`, Strix Halo) |
| Unified Memory | 128 GB total (~115 GiB Linux `MemTotal` + 8 GiB UEFI UMA) → **~107 GiB unlocked for GPU** (`8 GiB` kept for OS) |
| OS / Kernel | Ubuntu 26.04.1 LTS · Kernel `7.0.0-44-generic` |
| ML Runtime | PyTorch `2.13.0+rocm7.1` (`HIP 7.1.52802`, `torch.cuda.is_available() == True`) |
| Voice Stack | `faster-whisper-large-v3-turbo` (`CT2`, 8 CPU threads, `MemoryMax=3G`) + `Piper` (`de_DE-thorsten-high.onnx`, `MemoryMax=1G`) |

---

## 1. Unlock ~107 GiB Unified GPU Memory (`bosgame-gpu-mem`)

By default Linux caps the AMD iGPU's GTT shared memory limit well below total system RAM. [`scripts/bosgame-gpu-mem`](scripts/bosgame-gpu-mem) calculates the exact `ttm.pages_limit` dynamically from `/proc/meminfo` (leaving a configurable `8 GiB` reserve for the OS), writes it cleanly to `/etc/default/grub.d/90-bosgame-m5-gpu.cfg`, and applies it on boot via [`configs/bosgame-gpu-mem.service`](configs/bosgame-gpu-mem.service).

```bash
sudo install -m 755 scripts/bosgame-gpu-mem /usr/local/sbin/bosgame-gpu-mem
sudo cp configs/bosgame-gpu-mem.service /etc/systemd/system/bosgame-gpu-mem.service

# Preview calculated page limit (default reserves 8 GiB for Linux)
sudo /usr/local/sbin/bosgame-gpu-mem show

# Persist ttm.pages_limit into GRUB and enable boot service
sudo /usr/local/sbin/bosgame-gpu-mem persist
sudo systemctl daemon-reload
sudo systemctl enable bosgame-gpu-mem.service

# Reboot so amdgpu initializes the full GTT pool cleanly
sudo reboot
```

After reboot, verify:

```bash
/usr/local/sbin/bosgame-gpu-mem show
cat /proc/cmdline | grep ttm.pages_limit
```

---

## 2. Verify ROCm 7.1 + PyTorch on Radeon 8060S

Once booted with the expanded GTT pool, verify PyTorch sees the Radeon 8060S with full unified memory:

```bash
python3 -c "import torch; print('torch:', torch.__version__, 'hip:', torch.version.hip, 'avail:', torch.cuda.is_available(), 'dev:', torch.cuda.get_device_name(0))"
```

Expected output:
```text
torch: 2.13.0+rocm7.1 hip: 7.1.52802 avail: True dev: AMD Radeon 8060S
```

With ~107 GiB accessible to ROCm, heavy image generation (`Qwen-Image`), 3D mesh pipelines (`Hunyuan3D-2`), and large open-weight models fit without OOMs on a compact consumer mini-PC.

---

## 3. Always-On Offline Voice Stack (CPU-Only, Zero VRAM Impact)

Because the Ryzen AI Max+ 395 has 16 fast Zen 5 cores, you can run **Faster-Whisper Large-v3-Turbo** (STT on `:8093`) and **Piper Neural TTS** (TTS on `:8094`) continuously on CPU (`Nice=10`, `< 4 GB` total RAM cap) without ever stealing GPU memory from ROCm workloads:

- [`configs/hermes-stt.service`](configs/hermes-stt.service) — `deepdml/faster-whisper-large-v3-turbo-ct2`, 8 threads, `MemoryMax=3G`
- [`configs/hermes-tts.service`](configs/hermes-tts.service) — Piper `de_DE-thorsten-high.onnx` (swap any Piper voice model), `MemoryMax=1G`

---

## 4. Lossless ROCm 7.1 Speed Tuning (`gfx1151`) — Measured Benchmarks & Real Pitfalls

Everything below keeps the **exact same checkpoints, step counts, and lossless math** (no Turbo checkpoints, no step reduction, no TeaCache, no lower-bit quantization).

### Measured Before / After (`Radeon 8060S`, `torch 2.13.0+rocm7.1`)

| Pipeline / Workload | Baseline | Optimized (Lossless) | Speedup | Notes |
|---|---|---|---|---|
| **Hunyuan3D-2mv Shape** (50 steps, `octree=380`) | `283.85 s` (DiT `140.7 s` + VAE `143.1 s`) | **`198.87 s`** (DiT **`91.4 s`** + VAE `107.5 s`) | **1.43×** (DiT **1.54×**) | `torch.compile(pipe.model)` + `TunableOp` + `num_chunks=100000` |
| **Hunyuan3D-Paint** (`16k` faces) | `44.33 s` + `11–16 s` reload | **`43.97 s`** (0 reload) | **~16–34 s** saved/prop | `WORKER_IDLE_UNLOAD_S=3600` + cached `BackgroundRemover` |
| **Qwen-Image-2.1** (`1920x640`, 40 steps, `fp16`) | `196.32 s` (`4.91 s/step`) | **`172.95 s`** (**`161.17 s`** w/ `DPM=high`) | **1.14×** (**1.22×** w/ `DPM=high`) | `torch.compile(transformer, dynamic=True)` + `TunableOp` + `inference_mode` (PSNR `41.96 dB`) |
| **Qwen-Image-2.1** (`multi_ref_edit` `1024²`, 40 steps) | `195.58 s` | **`162.64 s`** | **1.20×** | Saves `~99 s` across 3 ref views per prop (PSNR `54.27 dB`) |
| **Qwen-Image-2.1** (`1536x1536`, 10 steps) | `194.75 s` | **`179.85 s`** | **1.08×** | PSNR `52.31 dB` |
| **5-Model ROCm Audio Stack** (`torch 2.13+rocm7.1`) | Broken ARM64/CUDA leftovers | **All 5 native ROCm 7.1** | Production ready | `Drama 3` (`20.5–36.0 s`, `71.5 GiB` peak), `VoxCPM2` (`3.86 it/s`, RTF `0.61`), `IndexTTS-2.5` (RTF `0.40–0.53`), `TangoFlux` (`27.3–29.0 s`), `MiniMax-Music3` (`137–138 s`/15 s) |

### What Actually Speeds Up `gfx1151` — and What Broke

1. **System HSA `LD_PRELOAD` is mandatory:** On Ubuntu 26.04 + `torch 2.13.0+rocm7.1`, importing PyTorch ROCm without `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1` segfaults on `gfx1151`.
2. **Watch for the PyPI `triton` vs. `triton-rocm` collision:** Installing packages like `openai-whisper` can pull PyPI `triton==3.9.0` on top of `triton-rocm==3.7.1`, leaving mismatched files inside `site-packages/triton/` so every `torch.compile` crashes with `ImportError: cannot import name '_load_shared_fp4_repacked'`. Fix: `uv pip uninstall triton && uv pip install --reinstall --no-deps triton-rocm==3.7.1 --index-url https://download.pytorch.org/whl/rocm7.1`.
3. **Isolate `PYTORCH_TUNABLEOP_ENABLED=1` away from HIP-Graph pipelines:** One offline tuning pass (`PYTORCH_TUNABLEOP_TUNING=1` → replay `TUNING=0` over 147 tuned GEMMs) speeds up `Qwen-Image` and `Hunyuan3D-2mv` measurably, **but crashes Fish Audio `Drama 3`** (`Hip error: operation not permitted when stream is capturing (900)` in `hipblaslt.cpp`) during its internal HIP graph bucket capture. Keep `PYTORCH_TUNABLEOP_ENABLED=0` globally ([`scripts/rocm-perf-env.sh`](scripts/rocm-perf-env.sh)) and export `=1` per-worker only for non-graph services.
4. **Measured `gfx1151` traps to avoid:**
   - **`Qwen-Image-2.1` dtype:** Keep `float16` — `bfloat16` was **46% slower** at `1536x1536` (`285.4 s` vs `194.8 s` for 10 steps) despite identical AOTriton Flash-SDPA availability.
   - **`Hunyuan3D-2mv` `num_chunks`:** `20,000` (default) wastes `143 s` in 2,766 tiny Volume Decoding chunks; `100,000` drops VAE decode to `107 s` (`7.98 GB` peak), while `200,000` / `400,000` regress back to `~138 s`.
   - **`VoxCPM2 optimize=True`:** `torch.compile` inside VoxCPM2 runs **15% slower** (`3.29 it/s` vs `3.86 it/s`) plus a `76 s` warmup — keep `optimize=False`.
   - **Don't compile everything blindly:** `QwenImage21FlexAttnProcessor` and `MiniMax-Music3` fail Inductor lowering (`CantSplit`) on ROCm, `Hunyuan` `ShapeVAE` hits `recompile_limit=8`, `Paint` UNet compile saves only `~3.3 s` for `110 s` warmup, and `TangoFlux` recompiles per prompt length.
5. **`torchaudio 2.11` + `torchcodec` trap:** PyPI `torchcodec` links `libnvrtc.so.13` (CUDA 13) and crashes on ROCm when `torchaudio.save()` runs (e.g. inside `IndexTTS-2.5`). Monkey-patch `torchaudio.load` / `torchaudio.save` with `soundfile`.
6. **OS & GPU DPM tuning:** Apply [`configs/90-bosgame-perf.conf`](configs/90-bosgame-perf.conf) (`vm.swappiness = 10` avoids swapping weights out of 115 GiB RAM) and set CPU governor + EPP to `performance` (helps Blender decimation, `xatlas`, and Whisper). Optional `echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level` locks `2900 MHz` sclk (`+7%` extra on `Qwen-Image-2.1`, `172.95 s → 161.17 s`, for `+5.3 W` higher idle draw: `11.1 W` vs `5.8 W`).

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into **Claude Code**, **Codex**, or **Hermes** on your Bosgame M5 (or Strix Halo Linux box):

```text
Configure this AMD Strix Halo machine (Bosgame M5 / Ryzen AI Max+ 395 / Radeon 8060S / 128 GB RAM, Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Bosgame-M5-Strix-Halo-AI-Setup

Steps:
1. Install scripts/bosgame-gpu-mem to /usr/local/sbin/bosgame-gpu-mem (chmod 755) and configs/bosgame-gpu-mem.service to /etc/systemd/system/.
2. Run `sudo /usr/local/sbin/bosgame-gpu-mem show` to verify MemTotal and target GPU GiB (default 8 GiB OS reserve), then run `persist` and enable bosgame-gpu-mem.service.
3. Install configs/90-bosgame-perf.conf to /etc/sysctl.d/90-bosgame-perf.conf (`sysctl --system`) and set cpufreq scaling_governor + energy_performance_preference to performance.
4. Reboot if needed so `ttm.pages_limit` is active in /proc/cmdline, then verify PyTorch ROCm 7.1 detects `AMD Radeon 8060S` (`torch.cuda.is_available() == True`) with `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1`.
5. Use scripts/rocm-perf-env.sh as the base ROCm 7.1 env (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `MIOPEN_FIND_MODE=FAST`); keep `PYTORCH_TUNABLEOP_ENABLED=0` for HIP-graph apps (like Drama 3) and enable `=1` only for eager/Inductor workers (`Qwen-Image`, `Hunyuan3D-2mv` with `num_chunks=100000`). Ensure PyPI `triton` never overwrites `triton-rocm==3.7.1`.
6. Optionally install the CPU-only offline voice services (configs/hermes-stt.service on :8093 using deepdml/faster-whisper-large-v3-turbo-ct2 and configs/hermes-tts.service on :8094 using Piper).
```

---

**More recipes & benchmarks:** [batschu.com](https://batschu.com) · **X:** [@ZWc2i569131](https://x.com/ZWc2i569131)
