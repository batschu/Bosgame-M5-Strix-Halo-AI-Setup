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

## Copy-Paste AI-Agent Install Prompt

Paste this directly into **Claude Code**, **Codex**, or **Hermes** on your Bosgame M5 (or Strix Halo Linux box):

```text
Configure this AMD Strix Halo machine (Bosgame M5 / Ryzen AI Max+ 395 / Radeon 8060S / 128 GB RAM, Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Bosgame-M5-Strix-Halo-AI-Setup

Steps:
1. Install scripts/bosgame-gpu-mem to /usr/local/sbin/bosgame-gpu-mem (chmod 755) and configs/bosgame-gpu-mem.service to /etc/systemd/system/.
2. Run `sudo /usr/local/sbin/bosgame-gpu-mem show` to verify MemTotal and target GPU GiB (default 8 GiB OS reserve), then run `persist` and enable bosgame-gpu-mem.service.
3. Confirm whether a reboot is needed for `ttm.pages_limit` in /proc/cmdline, and after reboot verify `bosgame-gpu-mem show` matches the kernel cmdline.
4. Verify PyTorch ROCm 7.1 detects `AMD Radeon 8060S` (`torch.cuda.is_available() == True`).
5. Optionally install the CPU-only offline voice services (configs/hermes-stt.service on :8093 using deepdml/faster-whisper-large-v3-turbo-ct2 and configs/hermes-tts.service on :8094 using Piper).
```

---

**More recipes & benchmarks:** [batschu.com](https://batschu.com) · **X:** [@ZWc2i569131](https://x.com/ZWc2i569131)
