"""Environment capture for result artifacts.

Every measurement records the machine it came from. Clocks and temperature
are read before and after a run so thermal drift can be flagged instead of
silently widening the tail.
"""

import os
import platform
import subprocess
import sys

from .units import PERCENT, to_gb

CLOCK_DROP_PCT = 5.0
TEMP_RISE_C = 10.0

_QUERY = ("clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,"
          "memory.used,memory.total")


def _nvidia_smi(args: list) -> str:
    try:
        out = subprocess.run(["nvidia-smi"] + args, capture_output=True,
                             text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def device_block(index: int = 0) -> dict:
    """Static facts about the GPU and the software stack around it."""
    block = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "container_image": os.environ.get("LLMPERF_CONTAINER_IMAGE", "unknown"),
        "ncu_available": os.environ.get("LLMPERF_NCU_AVAILABLE", "unverified"),
    }
    try:
        import torch
        block["torch"] = torch.__version__
        block["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(index)
            block.update({
                "gpu_name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_total_gb": round(to_gb(props.total_memory), 2),
                "multiprocessors": props.multi_processor_count,
            })
    except ImportError:
        block["torch"] = None

    driver = _nvidia_smi(["--query-gpu=driver_version", "--format=csv,noheader"])
    if driver:
        block["driver"] = driver.splitlines()[0].strip()
    return block


def sample_clocks(index: int = 0) -> dict:
    """One reading of the volatile counters."""
    raw = _nvidia_smi([f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits",
                       "-i", str(index)])
    if not raw:
        return {}
    fields = [f.strip() for f in raw.splitlines()[0].split(",")]
    keys = ["sm_clock_mhz", "mem_clock_mhz", "temperature_c", "power_w",
            "utilization_pct", "memory_used_mb", "memory_total_mb"]
    sample = {}
    for key, value in zip(keys, fields):
        try:
            sample[key] = float(value)
        except ValueError:
            sample[key] = None
    return sample


def thermal_verdict(before: dict, after: dict) -> dict:
    """Flag a run whose clocks fell or whose temperature climbed while timing.

    A flagged run is not discarded automatically; it is marked so the report
    can show which numbers were taken on a hot or throttled card.
    """
    verdict = {"thermally_suspect": False, "reasons": []}
    if not before or not after:
        verdict["reasons"].append("clock sampling unavailable")
        return verdict

    t0, t1 = before.get("temperature_c"), after.get("temperature_c")
    if t0 is not None and t1 is not None and t1 - t0 > TEMP_RISE_C:
        verdict["thermally_suspect"] = True
        verdict["reasons"].append(f"temperature rose {t1 - t0:.0f}C during the run")

    c0, c1 = before.get("sm_clock_mhz"), after.get("sm_clock_mhz")
    if c0 and c1 and c0 > 0:
        drop = (c0 - c1) / c0 * PERCENT
        if drop > CLOCK_DROP_PCT:
            verdict["thermally_suspect"] = True
            verdict["reasons"].append(f"sm clock fell {drop:.1f} percent during the run")
    return verdict


def try_lock_clocks(index: int = 0) -> dict:
    """Attempt to pin the SM clock. Shared pods usually refuse; record which."""
    if os.environ.get("LLMPERF_NO_CLOCK_LOCK") == "1":
        return {"attempted": False, "locked": False, "detail": "disabled by env"}
    raw = _nvidia_smi(["--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits",
                       "-i", str(index)])
    if not raw:
        return {"attempted": False, "locked": False, "detail": "nvidia-smi unavailable"}
    target = raw.splitlines()[0].strip()
    out = _nvidia_smi(["-i", str(index), "-lgc", f"{target},{target}"])
    locked = bool(out) and "not supported" not in out.lower()
    return {"attempted": True, "locked": locked, "target_mhz": target, "detail": out[:200]}
