# VRAM Hard Cap (PyTorch) by_steve_lasmin

Hard-caps PyTorch's CUDA VRAM allocator using `torch.cuda.set_per_process_memory_fraction()` without modifying any ComfyUI core `.py` files. Designed to keep massive video and image models (such as **LTX-2.5 22B Distilled INT8**) streaming cleanly over PCIe while preventing Windows desktop freezes, display glitches, or full 16 GB VRAM lockups.

---

## MUST-DO Requirements (Read First!)

1. **MUST add `--disable-dynamic-vram` to your ComfyUI launch script (`.bat` / CLI):**
   ComfyUI's newer Dynamic VRAM (`comfy-aimdo`) allocates staged weights outside PyTorch's caching allocator, completely bypassing `set_per_process_memory_fraction`. Without `--disable-dynamic-vram`, this node **cannot** cap Stage 2 / staged model VRAM.
2. **MUST NOT use `BlockSwapLTX` (`ComfyUI-JITBlockSwap`) with this setup:**
   Running `BlockSwapLTX` alongside `--disable-dynamic-vram` triggers `CUDA error: invalid argument` (`cudaErrorInvalidValue`) on Windows due to pinned-memory / `mmap` / sibling-clone conflicts — and it is completely unnecessary once ComfyUI streams offloaded weights cleanly under this cap. **Bypass or delete `BlockSwapLTX`.**
3. **Avoid `--lowvram` on 16 GB cards:**
   ComfyUI automatically performs partial offloading in normal mode. Combining `--lowvram` + `--cache-none` on Windows can trigger `mmap` `access violation` crashes on 20+ GB `.safetensors` files.

### Recommended Launch Command (Windows Portable)
```bat
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --disable-dynamic-vram --disable-smart-memory --disable-xformers --cache-none
```
*Tip: If you ever see a Windows `mmap` `access violation` on consecutive runs with `--cache-none`, add `--disable-mmap` or switch `--cache-none` to `--cache-lru 1`.*

*Optional `.bat` override (sets the startup cap before any workflow runs):*
```bat
set COMFY_VRAM_LIMIT_GB=14.4
```

---

## Where to Place the Node in Your Workflow

Even though this package applies the default cap (`14.4 GiB`) automatically on ComfyUI startup, placing the node inline lets you tune the limit per workflow and flush cache at key boundaries:

1. **Right after your Diffusion Model loader (`UNETLoader` / `Load Diffusion Model`):**
   `UNETLoader` -> **`VRAM Hard Cap (PyTorch) by_steve_lasmin`** (`any_input` -> `any_output`) -> LoRA / Model Patch / Sampler.
2. **Right after your Text Encoder loader (`CLIPLoader` / `GPUCLIPLoader`):**
   `GPUCLIPLoader` -> **`VRAM Hard Cap (PyTorch) by_steve_lasmin`** (`any_input` -> `any_output`) -> `CLIPTextEncode` (Positive & Negative).

> **Note:** ComfyUI skips disconnected nodes. Always wire `any_input` -> `any_output` inline in an active branch.

---

## Parameters

* **`limit_gib`** (`FLOAT`, default `14.4`): Maximum GiB PyTorch's CUDA allocator is allowed to reserve. Set to `0.0` to remove the cap (`fraction = 1.0`).
* **`empty_cache_first`** (`BOOLEAN`, default `True`): Runs `torch.cuda.empty_cache()` right before setting the fraction.
* **`any_input` -> `any_output`** (`*`): Wildcard pass-through for `MODEL`, `CLIP`, `VAE`, `LATENT`, etc.
* **`status`** (`STRING`): Human-readable log of the active GPU, GiB ceiling, and applied fraction.

---

## Recommended `limit_gib` Settings by GPU VRAM

Leave roughly **1.2 – 1.8 GiB** below your GPU's physical capacity for Windows DWM, your browser UI, and CUDA/cuBLAS context overhead:

| GPU VRAM Tier | Example Cards | Recommended `limit_gib` | Extra Tips |
| :--- | :--- | :--- | :--- |
| **16 GB** | RTX 4070 Ti SUPER, 4080, 5070 Ti, 4060 Ti 16G | **`14.0 – 14.4`** | Tested sweet spot (`14.4` = `fraction 0.9005`). Pairs great with `--disable-dynamic-vram`. |
| **12 GB** | RTX 3060 12G, 4070, 4070 SUPER, 3080 12G | **`10.2 – 10.6`** | Add `--reserve-vram 2` if Windows/browser stays heavy; use Tiled VAE Decode for high-res video. |
| **8 GB** | RTX 3070, 4060, 3060 Ti, 2070 SUPER | **`6.4 – 6.8`** | Always use **Tiled VAE Decode** (e.g., `LTXVSpatioTemporalTiledVAEDecode`), disable browser hardware acceleration, and close GPU-heavy apps. |

### Recommended NVIDIA Control Panel Setting (Windows)
In **NVIDIA Control Panel -> Manage 3D Settings -> Program Settings**, add your ComfyUI `python.exe` and set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**.

---

## Verified Test Rig & LTX-2.5 Benchmarks

* **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (16 GB VRAM)
* **CPU:** Intel Core i9-10900K
* **RAM:** 64 GB DDR4
* **Software:** ComfyUI `0.46.0` (Frontend `1.59.15`, PyTorch `2.13.0+cu130`, Python `3.13.12`)
* **Workload:** **LTX-2.5 22B Distilled INT8 ConvRot** — 2-Stage Pipeline (8-step Stage 1 + x2 Latent Upscale + 3-step Stage 2) generating **15 seconds @ 1280x1920 px** (361 frames @ 24 fps) with `limit_gib = 14.4`

| Consecutive Run | Stage 1 (8 steps) | Stage 2 (3 steps, 1280x1920) | Total Prompt Time |
| :--- | :--- | :--- | :--- |
| **Run 1** (1x sampler) | `1m 17s` (`9.63s/it`) | `2m 13s` (`44.39s/it`) | **`332.82 s`** (~5m 33s) |
| **Run 2** (`res_2s`, 2x evals/step) | `2m 44s` (`20.55s/it`) | `2m 13s` (`44.47s/it`) | **`431.35 s`** (~7m 11s) |
| **Run 3** (1x sampler, back-to-back) | `1m 17s` (`9.63s/it`) | `2m 12s` (`44.19s/it`) | **`365.68 s`** (~6m 06s) |

![GPU-Z Telemetry Under Load](gpu-z-benchmark.png)

---

## Author & Support

Created by **Steve Lasmin** (`Eklipsis` / Comfy Registry: `stevelasmin4real`)
* **YouTube:** https://www.youtube.com/stevelasmin
* **Boosty:** https://boosty.to/stevelasmin
* **Email:** real.eclipse@gmail.com
