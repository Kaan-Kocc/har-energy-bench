"""Measurement harness: wall time, CPU time, peak RAM and energy of one operation.

How each quantity is obtained
-----------------------------
time      : time.perf_counter() around the call (wall-clock seconds).
cpu       : process CPU time (user + system, all threads, children included)
            from psutil. cpu / time = average number of busy cores (utilisation).
peak RAM  : Linux - the kernel's peak resident set size (VmHWM) is reset to the
            current RSS just before the call (write "5" to /proc/self/clear_refs)
            and read right after it, so the peak is exact, not sampled.
            Other OSes - a background thread samples the RSS every 1 ms.
            We report the absolute peak and the increase over the pre-call RSS
            (delta peak = extra memory the operation needed).
energy    : CodeCarbon OfflineEmissionsTracker in "process" tracking mode,
            started/stopped around the call. It reports CPU energy, RAM energy
            and total energy (kWh -> converted to J) and CO2-equivalent
            emissions using the Turkish grid carbon intensity.

Batch protocol for short operations
-----------------------------------
A single call shorter than MIN_WINDOW_S is too short for a reliable energy
reading, so the call is repeated k times inside ONE energy window and time,
CPU time and energy are divided by k (same idea as the ~10 s batch windows of
Akpinar et al., 2026). Peak RAM always comes from the first, single call.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import re
import threading
import time
import warnings

import psutil

_PROC = psutil.Process()
_MB = 2.0 ** 20
_KWH_TO_J = 3.6e6

try:  # glibc: give freed heap memory back to the OS so RSS baselines are clean
    _LIBC = ctypes.CDLL("libc.so.6")
    _MALLOC_TRIM = _LIBC.malloc_trim
except Exception:  # macOS / Windows / musl
    _MALLOC_TRIM = None


def cleanup() -> None:
    gc.collect()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def rss_bytes() -> int:
    return _PROC.memory_info().rss


def cpu_seconds() -> float:
    t = _PROC.cpu_times()
    return t.user + t.system + getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0)


# ---------------------------------------------------------------------------
# Peak RSS
# ---------------------------------------------------------------------------
_HWM_RE = re.compile(r"VmHWM:\s+(\d+)\s+kB")


def _kernel_peak_supported() -> bool:
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        with open("/proc/self/status") as fh:
            return _HWM_RE.search(fh.read()) is not None
    except OSError:
        return False


class PeakRSS:
    """Context-free helper: start() before the call, stop() right after it."""

    def __init__(self):
        self.kernel = _kernel_peak_supported()
        self._stop = threading.Event()
        self._peak = 0
        self._thread = None

    def start(self) -> None:
        if self.kernel:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")  # reset VmHWM to the current RSS
        else:
            self._peak = rss_bytes()
            self._stop.clear()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._peak = max(self._peak, rss_bytes())
            time.sleep(0.001)

    def stop(self) -> int:
        if self.kernel:
            with open("/proc/self/status") as fh:
                return int(_HWM_RE.search(fh.read()).group(1)) * 1024
        self._stop.set()
        self._thread.join()
        return max(self._peak, rss_bytes())

    @property
    def method(self) -> str:
        return "kernel_VmHWM" if self.kernel else "sampled_1ms"


# ---------------------------------------------------------------------------
# Energy (CodeCarbon)
# ---------------------------------------------------------------------------
class EnergyMeter:
    def __init__(self, country_iso: str = "TUR", measure_power_secs: float = 1.0):
        self.country_iso = country_iso
        self.measure_power_secs = measure_power_secs
        warnings.filterwarnings("ignore", module="codecarbon")
        from codecarbon import OfflineEmissionsTracker  # noqa: F401  (fail early if missing)
        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        self._cls = OfflineEmissionsTracker
        self.info = {}

    def tracker(self):
        return self._cls(
            country_iso_code=self.country_iso,
            tracking_mode="process",
            measure_power_secs=self.measure_power_secs,
            log_level="error",
            output_methods=[],
            allow_multiple_runs=True,
        )

    def read(self, tracker) -> dict:
        d = tracker.final_emissions_data
        if not self.info:
            self.info = {
                "codecarbon_cpu_model": getattr(d, "cpu_model", None),
                "codecarbon_cpu_count": getattr(d, "cpu_count", None),
                "codecarbon_ram_total_GB": getattr(d, "ram_total_size", None),
                "codecarbon_tracking_mode": getattr(d, "tracking_mode", None),
                "codecarbon_country": getattr(d, "country_name", None),
                "codecarbon_version": getattr(d, "codecarbon_version", None),
            }
        e_tot = d.energy_consumed * _KWH_TO_J
        return {
            "energy_J": e_tot,
            "cpu_energy_J": d.cpu_energy * _KWH_TO_J,
            "ram_energy_J": d.ram_energy * _KWH_TO_J,
            "co2_mg": d.emissions * 1e6,  # kg -> mg
            "window_s": d.duration,
            "ci_kg_per_kWh": (d.emissions / d.energy_consumed) if d.energy_consumed else float("nan"),
        }


# ---------------------------------------------------------------------------
# The measurement of one operation
# ---------------------------------------------------------------------------
class Meter:
    def __init__(self, min_window_s: float = 1.0, max_batch: int = 500,
                 country_iso: str = "TUR", measure_power_secs: float = 1.0):
        self.min_window_s = min_window_s
        self.max_batch = max_batch
        self.energy = EnergyMeter(country_iso, measure_power_secs)
        self.peak = PeakRSS()

    def run(self, fn):
        """Measure fn(). Returns (record dict, return value of the first call)."""
        # ---- single call: time, CPU, peak RAM, energy --------------------
        tracker = self.energy.tracker()          # built before the baseline
        cleanup()
        base = rss_bytes()
        self.peak.start()
        tracker.start()
        c0, t0 = cpu_seconds(), time.perf_counter()
        out = fn()
        t1, c1 = time.perf_counter(), cpu_seconds()
        peak = self.peak.stop()                   # read before tracker.stop()
        tracker.stop()
        e = self.energy.read(tracker)
        wall = t1 - t0
        rec = {
            "time_s": wall,
            "time_single_s": wall,
            "cpu_s": c1 - c0,
            "base_rss_MB": base / _MB,
            "peak_rss_MB": peak / _MB,
            "dpeak_MB": max(0.0, (peak - base) / _MB),
            "batch_k": 1,
            **e,
        }

        # ---- batch protocol for short calls ------------------------------
        # repeat until the window lasts at least min_window_s (time-based, so
        # a slow first "cold" call cannot make the window too short)
        if wall < self.min_window_s and self.max_batch > 1:
            tracker = self.energy.tracker()
            cleanup()
            tracker.start()
            k = 0
            c0, t0 = cpu_seconds(), time.perf_counter()
            while True:
                fn()
                k += 1
                if k >= self.max_batch or time.perf_counter() - t0 >= self.min_window_s:
                    break
            t1, c1 = time.perf_counter(), cpu_seconds()
            tracker.stop()
            e = self.energy.read(tracker)
            rec.update({
                "time_s": (t1 - t0) / k,
                "cpu_s": (c1 - c0) / k,
                "batch_k": k,
                "energy_J": e["energy_J"] / k,
                "cpu_energy_J": e["cpu_energy_J"] / k,
                "ram_energy_J": e["ram_energy_J"] / k,
                "co2_mg": e["co2_mg"] / k,
                "window_s": e["window_s"],
                "ci_kg_per_kWh": e["ci_kg_per_kWh"],
            })
        rec["util_cores"] = rec["cpu_s"] / rec["time_s"] if rec["time_s"] > 0 else float("nan")
        rec["p_avg_W"] = rec["energy_J"] / rec["time_s"] if rec["time_s"] > 0 else float("nan")
        return rec, out


def overhead_probe(meter: Meter, n: int = 5) -> dict:
    """Energy/time of an EMPTY window, to show the tracker overhead is negligible."""
    vals = []
    for _ in range(n):
        tr = meter.energy.tracker()
        tr.start()
        tr.stop()
        vals.append(meter.energy.read(tr))
    return {
        "empty_window_energy_J_median": sorted(v["energy_J"] for v in vals)[n // 2],
        "empty_window_s_median": sorted(v["window_s"] for v in vals)[n // 2],
    }


def thread_info() -> dict:
    """Actual BLAS/OpenMP thread pools seen by this process."""
    try:
        from threadpoolctl import threadpool_info
        return {f"{p.get('internal_api')}_threads": p.get("num_threads") for p in threadpool_info()}
    except Exception:
        return {}


def env_threads() -> str:
    return os.environ.get("OMP_NUM_THREADS", "default")
