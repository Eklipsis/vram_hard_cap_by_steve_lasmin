import os
import torch

# Default hard cap for PyTorch CUDA caching allocator (in GiB, matching Windows Task Manager).
# 14.4 GiB leaves ~0.5-0.6 GiB for CUDA/cuBLAS/cuDNN context so total process stays near ~15.0 GiB on 16 GB GPUs.
# Set to 0 (or set COMFY_VRAM_LIMIT_GB=0 in your .bat file) to disable auto-capping on startup.
DEFAULT_LIMIT_GIB = 14.4
DEFAULT_DEVICE = 0


class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


ANY = AnyType("*")


def apply_vram_cap(limit_gib: float, device_index: int = 0) -> str:
    if not torch.cuda.is_available():
        msg = "[VRAMHardCap by_steve_lasmin] CUDA unavailable, cap not applied."
        print(msg)
        return msg

    props = torch.cuda.get_device_properties(device_index)
    total_gib = props.total_memory / (1024 ** 3)

    if limit_gib <= 0 or limit_gib >= total_gib:
        fraction = 1.0
        effective_gib = total_gib
    else:
        fraction = max(0.05, min(1.0, limit_gib / total_gib))
        effective_gib = total_gib * fraction

    torch.cuda.set_per_process_memory_fraction(fraction, device_index)
    msg = (
        f"[VRAMHardCap by_steve_lasmin] GPU {device_index} ({props.name}): "
        f"PyTorch limit = {effective_gib:.2f} / {total_gib:.2f} GiB "
        f"(fraction={fraction:.4f})"
    )
    print(msg)
    return msg


# Automatically applied when ComfyUI starts, before any models are loaded
try:
    env_val = os.environ.get("COMFY_VRAM_LIMIT_GB", "").strip()
    startup_limit = float(env_val) if env_val else DEFAULT_LIMIT_GIB
    if startup_limit > 0:
        apply_vram_cap(startup_limit, DEFAULT_DEVICE)
except Exception as e:
    print(f"[VRAMHardCap by_steve_lasmin] Error setting startup limit: {e}")


class VRAMHardCapBySteveLasmin:
    DESCRIPTION = (
        "Hard-caps PyTorch's CUDA VRAM allocator via torch.cuda.set_per_process_memory_fraction "
        "to stop heavy video/image models (like LTX-2.5 22B) from pinning 100% of VRAM and starving Windows.\n\n"
        "=== MUST-DO REQUIREMENTS ===\n"
        "1. Launch ComfyUI with --disable-dynamic-vram (REQUIRED! Dynamic VRAM bypasses PyTorch's allocator).\n"
        "2. DO NOT use BlockSwapLTX (ComfyUI-JITBlockSwap) alongside --disable-dynamic-vram — it causes "
        "'CUDA error: invalid argument' and is unnecessary once this cap streams weights cleanly over PCIe.\n"
        "3. Wire this node inline right after your Diffusion Model loader (UNETLoader) and/or CLIP/Text Encoder loader "
        "(CLIPLoader / GPUCLIPLoader) so the cap is enforced before sampling begins.\n\n"
        "=== RECOMMENDED limit_gib PRESETS ===\n"
        "• 16 GB GPU (e.g., RTX 4070 Ti SUPER / 4080 / 5070 Ti): 14.0 – 14.4 GiB\n"
        "• 12 GB GPU (e.g., RTX 3060 / 4070 / 4070 SUPER): 10.2 – 10.6 GiB\n"
        "•  8 GB GPU (e.g., RTX 3070 / 4060): 6.4 – 6.8 GiB (also use Tiled VAE Decode)\n"
        "•  0.0 GiB: Disables the cap (restores fraction=1.0).\n\n"
        "Tip: Click the node's (?) Help button for full setup flags, NVIDIA settings, and 15s 1280x1920 LTX-2.5 benchmarks."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "limit_gib": (
                    "FLOAT",
                    {
                        "default": DEFAULT_LIMIT_GIB,
                        "min": 0.0,
                        "max": 128.0,
                        "step": 0.1,
                        "tooltip": (
                            "Hard ceiling for PyTorch's CUDA allocator in GiB (leaves ~0.5-1.5 GiB below total card VRAM "
                            "for Windows DWM, browser, and CUDA/cuBLAS context). "
                            "Presets: 16GB GPU -> 14.0-14.4 | 12GB GPU -> 10.2-10.6 | 8GB GPU -> 6.4-6.8 | 0.0 = uncapped. "
                            "MUST launch ComfyUI with --disable-dynamic-vram and WITHOUT BlockSwapLTX!"
                        ),
                    },
                ),
                "empty_cache_first": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Calls torch.cuda.empty_cache() right before applying the cap so previously reserved "
                            "unused PyTorch blocks are released cleanly. Keep True for best stability."
                        ),
                    },
                ),
            },
            "optional": {
                "any_input": (
                    ANY,
                    {
                        "tooltip": (
                            "Pass-through wire (MODEL, CLIP, VAE, LATENT, etc.). "
                            "Connect right after UNETLoader (diffusion_model) and/or CLIPLoader / GPUCLIPLoader (load_clip) "
                            "to guarantee execution before heavy GPU allocations."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = (ANY, "STRING")
    RETURN_NAMES = ("any_output", "status")
    OUTPUT_TOOLTIPS = (
        "Unmodified pass-through of any_input. Connect to the next node in your workflow.",
        "Formatted status line showing GPU name, active GiB cap, and exact PyTorch memory fraction.",
    )
    FUNCTION = "set_cap"
    CATEGORY = "utils/vram"

    def set_cap(self, limit_gib: float, empty_cache_first: bool, any_input=None):
        if empty_cache_first and torch.cuda.is_available():
            torch.cuda.empty_cache()
        status = apply_vram_cap(limit_gib, DEFAULT_DEVICE)
        return (any_input, status)


NODE_CLASS_MAPPINGS = {
    "VRAMHardCap_by_steve_lasmin": VRAMHardCapBySteveLasmin,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VRAMHardCap_by_steve_lasmin": "VRAM Hard Cap (PyTorch) by_steve_lasmin",
}
