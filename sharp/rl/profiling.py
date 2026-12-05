"""Lightweight per-step profiling: phase timers + GPU telemetry.

Used ONLY when cfg.profile is on (the smoke-test path), to answer "where does
the training step spend its wall time, and is the GPU the bottleneck — i.e. is
it worth parallelizing habitat across several GPUs?". The breakdown (habitat
sim / planner+FMM / map update / block ops) and GPU stats are written per-step
into history.csv as the t_* / gpu_* columns; nothing here runs when profile is
off, so a normal training run pays nothing.

GPU stats come from two sources:
  - torch.cuda.{memory_allocated,max_memory_allocated}: what the POLICY's torch
    context holds on the policy device. Cheap, no extra deps.
  - NVML (pynvml): whole-device memory + utilization%, which ALSO captures the
    habitat/EGL process (the likely bottleneck) — the number that tells you
    whether the GPU is saturated and worth splitting. Optional: if pynvml is not
    installed the gpu_util_pct/gpu_mem_used_mb columns are left at nan.
"""
from __future__ import annotations

import time

# NVML is optional — import lazily and degrade to nan if unavailable.
_NVML_OK = False
_NVML_HANDLE = None


def _nvml_init(device_index: int = 0) -> None:
    """Best-effort one-time NVML init for the given physical GPU index. Inside a
    SLURM cgroup the granted GPU is always logical 0."""
    global _NVML_OK, _NVML_HANDLE
    if _NVML_OK or _NVML_HANDLE is not None:
        return
    try:
        import pynvml
        pynvml.nvmlInit()
        _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
        _NVML_OK = True
    except Exception:
        _NVML_OK = False
        _NVML_HANDLE = None


def gpu_stats(device_index: int = 0) -> dict:
    """Return a dict of GPU telemetry (mb / percent), attributing THIS process's
    GPU memory to torch (the seg/pred models) vs non-torch (Habitat renderer +
    CUDA context). Missing values are nan so the CSV columns stay aligned. Safe to
    call every step.

    Memory attribution ("who is using GPU memory"):
      gpu_torch_reserved_mb  torch's caching-allocator pool = the seg + pred MODELS
                             (weights + activations + torch's reserve).
      gpu_proc_mem_mb        this worker process's TOTAL GPU memory (NVML per-PID)
                             = torch pool + Habitat renderer + CUDA context.
      gpu_nontorch_mem_mb    proc - torch_reserved ≈ Habitat scene mesh/textures/
                             framebuffers + the CUDA context (NOT visible to torch).
    So torch vs non-torch tells you whether the models or Habitat dominate a worker.
    """
    import os
    out = {
        'gpu_torch_mem_mb':      float('nan'),  # torch allocated (live model tensors)
        'gpu_torch_reserved_mb': float('nan'),  # torch caching pool (total torch claim)
        'gpu_torch_max_mem_mb':  float('nan'),  # torch peak since last reset
        'gpu_proc_mem_mb':       float('nan'),  # THIS process total on GPU (NVML per-PID)
        'gpu_nontorch_mem_mb':   float('nan'),  # proc - torch_reserved ≈ habitat + ctx
        'gpu_mem_used_mb':       float('nan'),  # whole-device used (NVML)
        'gpu_util_pct':          float('nan'),  # whole-device util% (NVML)
    }
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu_torch_mem_mb'] = torch.cuda.memory_allocated() / 1e6
            out['gpu_torch_reserved_mb'] = torch.cuda.memory_reserved() / 1e6
            out['gpu_torch_max_mem_mb'] = torch.cuda.max_memory_allocated() / 1e6
    except Exception:
        pass
    _nvml_init(device_index)
    if _NVML_OK and _NVML_HANDLE is not None:
        try:
            import pynvml
            mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
            util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
            out['gpu_mem_used_mb'] = mem.used / 1e6
            out['gpu_util_pct'] = float(util.gpu)
            # Per-process GPU memory: find our own PID in the compute-process list.
            try:
                mypid = os.getpid()
                for p in pynvml.nvmlDeviceGetComputeRunningProcesses(_NVML_HANDLE):
                    if int(p.pid) == mypid and p.usedGpuMemory is not None:
                        out['gpu_proc_mem_mb'] = float(p.usedGpuMemory) / 1e6
                        break
            except Exception:
                pass
        except Exception:
            pass
    # Non-torch (habitat + CUDA context) = process total minus torch's reserved pool.
    proc, resv = out['gpu_proc_mem_mb'], out['gpu_torch_reserved_mb']
    if proc == proc and resv == resv:  # both non-nan
        out['gpu_nontorch_mem_mb'] = max(0.0, proc - resv)
    return out


class StepTimer:
    """Accumulates wall-clock seconds per named phase within one env.step().

    Usage:
        st = StepTimer()
        with st('hab_step'):
            ...
        timings = st.as_dict()   # {'t_hab_step': ..., ...}
    """

    def __init__(self) -> None:
        self._acc: dict[str, float] = {}
        self._t0: float = 0.0
        self._name: str = ''

    def __call__(self, name: str) -> 'StepTimer':
        self._name = name
        return self

    def __enter__(self) -> 'StepTimer':
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        dt = time.perf_counter() - self._t0
        self._acc[self._name] = self._acc.get(self._name, 0.0) + dt

    def add(self, name: str, seconds: float) -> None:
        self._acc[name] = self._acc.get(name, 0.0) + float(seconds)

    def as_dict(self) -> dict:
        return {f't_{k}': v for k, v in self._acc.items()}
