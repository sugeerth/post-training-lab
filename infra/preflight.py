#!/usr/bin/env python3
"""Preflight checks before training. No third-party arg libs."""
import argparse
import os
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description="Preflight checks for post-training pipeline.")
    parser.add_argument("--require-cuda", action="store_true", help="Exit nonzero if CUDA is not available.")
    args = parser.parse_args()

    # Detect device
    device = "cpu"
    cuda_available = False
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            cuda_available = True
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
    except Exception as e:
        print(f"torch import failed: {e}")
        torch = None

    print(f"Device: {device}")

    if cuda_available and torch is not None:
        idx = 0
        name = torch.cuda.get_device_name(idx)
        cap_major, cap_minor = torch.cuda.get_device_capability(idx)
        cap = float(f"{cap_major}.{cap_minor}")
        props = torch.cuda.get_device_properties(idx)
        vram_total = props.total_memory / (1024 ** 3)
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            vram_free = free_bytes / (1024 ** 3)
        except Exception:
            vram_free = float("nan")
        bf16_supported = cap >= 8.0
        print(f"GPU name: {name}")
        print(f"VRAM total: {vram_total:.2f} GiB")
        print(f"VRAM free:  {vram_free:.2f} GiB")
        print(f"Compute capability: {cap_major}.{cap_minor}")
        print(f"bf16 supported: {bf16_supported}")
    elif device == "mps":
        print("MPS backend available (Apple Silicon).")
    else:
        print("No CUDA GPU detected.")

    # Version reporting
    def _ver(modname):
        try:
            mod = __import__(modname)
            return getattr(mod, "__version__", "unknown")
        except Exception as e:
            return f"not installed ({e.__class__.__name__})"

    print(f"torch:        {_ver('torch')}")
    print(f"transformers: {_ver('transformers')}")
    print(f"trl:          {_ver('trl')}")
    print(f"peft:         {_ver('peft')}")
    print(f"bitsandbytes: {_ver('bitsandbytes')}")
    print(f"unsloth:      {_ver('unsloth')}")

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    print(f"HF_HOME: {hf_home}")
    try:
        os.makedirs(hf_home, exist_ok=True)
        usage = shutil.disk_usage(hf_home)
        print(f"Free disk on HF_HOME path: {usage.free / (1024 ** 3):.2f} GiB "
              f"(total {usage.total / (1024 ** 3):.2f} GiB)")
    except Exception as e:
        print(f"Could not stat HF_HOME path: {e}")

    if args.require_cuda and not cuda_available:
        print("ERROR: --require-cuda was set, but CUDA is not available.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
