"""NVIDIA GPU detection: decides whether the local backend is offered (PLAN §5.2).

nvidia-smi ships with the NVIDIA driver, so its presence and answer are the cheapest
reliable signal; no CUDA import needed.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

# Measured 2026-10-31 (RTX 5070 Ti): Qwen3-4B Q4_K_M with an 8k context 3.8 GB, Confucius ASR 3.6 GB,
# plus ~0.5 GB headroom each for the call app and the desktop.
VRAM_FOR_GPU_ASR_MB = 8400
VRAM_FOR_LLM_ONLY_MB = 4400


@dataclass(frozen=True)
class GpuInfo:
    name: str
    total_mb: int
    free_mb: int


def nvidia_gpu() -> GpuInfo | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in first.split(",")]
    if len(parts) != 3:
        return None
    try:
        return GpuInfo(name=parts[0], total_mb=int(parts[1]), free_mb=int(parts[2]))
    except ValueError:
        return None


def local_plan(gpu: GpuInfo | None) -> str:
    """What the local version can run here: "gpu" (ASR + LLM on GPU), "llm_gpu" (LLM on GPU,
    ASR on CPU to save VRAM), or "none" (offer the API version only)."""
    if gpu is None:
        return "none"
    if gpu.free_mb >= VRAM_FOR_GPU_ASR_MB:
        return "gpu"
    if gpu.free_mb >= VRAM_FOR_LLM_ONLY_MB:
        return "llm_gpu"
    return "none"
