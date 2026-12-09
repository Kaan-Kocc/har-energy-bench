"""Hardware / software description of the machine that ran the experiments."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess

import psutil


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _hypervisor() -> str | None:
    if shutil.which("lscpu"):
        try:
            out = subprocess.check_output(["lscpu"], text=True)
            for line in out.splitlines():
                if line.startswith("Hypervisor vendor"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return None


def _version(mod: str) -> str | None:
    try:
        return importlib.import_module(mod).__version__
    except Exception:
        return None


def collect() -> dict:
    vm = psutil.virtual_memory()
    info = {
        "cpu_model": _cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
        "cpu_freq_MHz": getattr(psutil.cpu_freq(), "max", None) if psutil.cpu_freq() else None,
        "ram_total_GB": round(vm.total / 2**30, 2),
        "os": f"{platform.system()} {platform.release()}",
        "os_pretty": _os_pretty(),
        "hypervisor": _hypervisor(),
        "gpu": "none (CPU-only experiments)" if not shutil.which("nvidia-smi") else "NVIDIA GPU present (not used)",
        "rapl_available": os.path.isdir("/sys/class/powercap/intel-rapl"),
        "python": platform.python_version(),
        "env_threads": {k: v for k, v in os.environ.items()
                        if k.startswith(("OMP_", "OPENBLAS_", "MKL_", "BLIS_"))},
        "packages": {m: _version(m) for m in
                     ["numpy", "scipy", "sklearn", "pandas", "matplotlib", "psutil",
                      "codecarbon", "threadpoolctl", "joblib"]},
    }
    try:
        from threadpoolctl import threadpool_info
        info["thread_pools"] = [
            {k: p.get(k) for k in ("internal_api", "num_threads", "version", "architecture")}
            for p in threadpool_info()
        ]
    except Exception:
        pass
    return info


def _os_pretty() -> str:
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()
