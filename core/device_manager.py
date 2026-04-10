"""
QTE Device Manager — Dual-GPU Null Ledger Hardware Split
========================================================
GPU 0 (RTX 2080S) = Imaginary Ledger  → TRDO Watcher (persistent homology)
GPU 1 (RTX 4070)  = Real Ledger       → Lattice Renderer (Fold Operator)

The Null Ledger condition Σ(Real + Imaginary) = 0 is encoded
in the hardware itself. Two GPUs, one balance.
"""

from __future__ import annotations
import torch
import logging
from dataclasses import dataclass
from typing import Optional

from .constants import GPU_TRDO_WATCHER, GPU_LATTICE_RENDERER

log = logging.getLogger("QTE.device")


@dataclass
class GPUState:
    device_id: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int

    @property
    def free_gb(self) -> float:
        return self.free_mib / 1024.0

    @property
    def utilization_pct(self) -> float:
        return (self.used_mib / max(1, self.total_mib)) * 100.0


class DeviceManager:
    """
    Manages the dual-GPU split for the Quaternionic Toroidal Engine.

    Provides VRAM-aware tensor allocation, automatic device fallback,
    and memory pressure monitoring. Designed to coexist with LM Studio
    and the local AGI stack.
    """

    def __init__(self, force_cpu: bool = False):
        self.force_cpu = force_cpu
        self._cuda_available = torch.cuda.is_available() and not force_cpu
        self._gpu_count = torch.cuda.device_count() if self._cuda_available else 0

        # Device handles
        self.cpu = torch.device("cpu")
        self.renderer: torch.device = self.cpu    # Real Ledger (4070)
        self.watcher: torch.device = self.cpu     # Imaginary Ledger (2080S)
        self.dtype = torch.float32                # Default; fp16 where safe

        if self._cuda_available:
            self._assign_gpus()
        else:
            log.warning("CUDA not available — running on CPU. The lattice will be slow.")

    def _assign_gpus(self) -> None:
        """Assign GPUs based on actual hardware IDs from nvidia-smi."""
        if self._gpu_count >= 2:
            self.renderer = torch.device(f"cuda:{GPU_LATTICE_RENDERER}")
            self.watcher = torch.device(f"cuda:{GPU_TRDO_WATCHER}")
            log.info(
                f"Dual-GPU mode: Renderer=cuda:{GPU_LATTICE_RENDERER} "
                f"({torch.cuda.get_device_name(GPU_LATTICE_RENDERER)}), "
                f"Watcher=cuda:{GPU_TRDO_WATCHER} "
                f"({torch.cuda.get_device_name(GPU_TRDO_WATCHER)})"
            )
        elif self._gpu_count == 1:
            # Single GPU — both roles on device 0
            self.renderer = torch.device("cuda:0")
            self.watcher = torch.device("cuda:0")
            log.info(
                f"Single-GPU mode: both roles on cuda:0 "
                f"({torch.cuda.get_device_name(0)})"
            )

    def gpu_state(self, device_id: int) -> Optional[GPUState]:
        """Query current VRAM state for a GPU."""
        if not self._cuda_available or device_id >= self._gpu_count:
            return None
        total = torch.cuda.get_device_properties(device_id).total_memory
        reserved = torch.cuda.memory_reserved(device_id)
        allocated = torch.cuda.memory_allocated(device_id)
        total_mib = total // (1024 * 1024)
        used_mib = reserved // (1024 * 1024)
        free_mib = total_mib - used_mib
        return GPUState(
            device_id=device_id,
            name=torch.cuda.get_device_name(device_id),
            total_mib=total_mib,
            used_mib=used_mib,
            free_mib=free_mib,
        )

    def renderer_state(self) -> Optional[GPUState]:
        """VRAM state of the Real Ledger (RTX 4070)."""
        return self.gpu_state(GPU_LATTICE_RENDERER)

    def watcher_state(self) -> Optional[GPUState]:
        """VRAM state of the Imaginary Ledger (RTX 2080S)."""
        return self.gpu_state(GPU_TRDO_WATCHER)

    def safe_allocate(self, device: torch.device, size_mib: int,
                      min_free_mib: int = 512) -> bool:
        """
        Check whether we can safely allocate `size_mib` on `device`
        without pushing it below `min_free_mib` of headroom.
        """
        if device.type == "cpu":
            return True
        state = self.gpu_state(device.index or 0)
        if state is None:
            return False
        return (state.free_mib - size_mib) >= min_free_mib

    def to_renderer(self, tensor: torch.Tensor) -> torch.Tensor:
        """Move tensor to the Real Ledger GPU."""
        return tensor.to(self.renderer)

    def to_watcher(self, tensor: torch.Tensor) -> torch.Tensor:
        """Move tensor to the Imaginary Ledger GPU."""
        return tensor.to(self.watcher)

    def sync_all(self) -> None:
        """Synchronize both GPUs — ensures all CUDA ops are complete."""
        if self._cuda_available:
            torch.cuda.synchronize()

    def clear_cache(self, device: Optional[torch.device] = None) -> None:
        """Release cached VRAM. Use after large batch completions."""
        if not self._cuda_available:
            return
        if device is not None and device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()

    def status_report(self) -> str:
        """Full VRAM status report in Codex format."""
        lines = ["═══ QTE DEVICE STATUS ═══"]
        if not self._cuda_available:
            lines.append("  Mode: CPU-only (no CUDA)")
            return "\n".join(lines)

        lines.append(f"  GPUs detected: {self._gpu_count}")
        lines.append(f"  Renderer (Real Ledger): {self.renderer}")
        lines.append(f"  Watcher (Imaginary Ledger): {self.watcher}")

        for gpu_id in range(self._gpu_count):
            state = self.gpu_state(gpu_id)
            if state:
                lines.append(
                    f"  GPU {gpu_id} [{state.name}]: "
                    f"{state.free_mib} MiB free / {state.total_mib} MiB total "
                    f"({state.utilization_pct:.1f}% used)"
                )

        return "\n".join(lines)
