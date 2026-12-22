"""Hardware, Linux cgroup quota, CPU ISA detection, and optimal worker/thread planning."""

from __future__ import annotations

import math
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HostProfile:
    os_name: str
    arch: str
    logical_cpus: int
    physical_cpus: int
    cgroup_cpus: int | None
    effective_cpus: int
    ram_gb: float
    isa_flags: tuple[str, ...]


@dataclass(frozen=True)
class WorkerPlan:
    workers: int
    threads_per_worker: int
    reason: str


def _read_cgroup_cpu_limit() -> int | None:
    """Detect effective CPU quota inside Linux containers (Docker/K8s/Codex/Claude/Antigravity Cloud)."""
    if platform.system() != "Linux":
        return None

    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.exists():
        try:
            parts = v2.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
        except Exception:
            pass

    # cgroup v1 fallback
    q_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    p_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q_path.exists() and p_path.exists():
        try:
            quota = int(q_path.read_text().strip())
            period = int(p_path.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
        except Exception:
            pass

    return None


def _detect_physical_cpus(logical: int) -> int:
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip()
            val = int(out)
            if val > 0:
                return val
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            # Count unique (physical id, core id) pairs from /proc/cpuinfo
            pairs: set[tuple[str, str]] = set()
            phys = core = None
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif not line.strip():
                    if phys is not None and core is not None:
                        pairs.add((phys, core))
                    phys = core = None
            if pairs:
                return len(pairs)
        except Exception:
            pass
    return max(1, logical // 2) if logical >= 4 else max(1, logical)


def _detect_ram_gb() -> float:
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024**3), 2)
        except Exception:
            pass
    elif sys_name == "Linux":
        # Check cgroup memory limit first, then host /proc/meminfo
        limits = []
        for cpath in (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ):
            if cpath.exists():
                try:
                    raw = cpath.read_text().strip()
                    if raw.isdigit():
                        val = int(raw)
                        if 0 < val < (1 << 50):  # ignore sentinel "unlimited"
                            limits.append(val)
                except Exception:
                    pass
        try:
            for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    limits.append(kb * 1024)
                    break
        except Exception:
            pass
        if limits:
            return round(min(limits) / (1024**3), 2)
    return 8.0


def _detect_isa_flags() -> tuple[str, ...]:
    interesting = (
        "amx_tile",
        "amx_int8",
        "avx512f",
        "avx512_vnni",
        "avx512_bf16",
        "avx_vnni",
        "avx2",
        "fma",
        "f16c",
        "neon",
        "asimddp",
        "i8mm",
        "sve",
        "bf16",
    )
    found: list[str] = []
    sys_name = platform.system()
    if sys_name == "Linux":
        try:
            txt = Path("/proc/cpuinfo").read_text(errors="ignore").lower()
            for line in txt.splitlines():
                if line.startswith(("flags", "features")):
                    toks = set(line.split(":", 1)[1].split())
                    found = [f for f in interesting if f in toks]
                    break
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-a"], text=True, stderr=subprocess.DEVNULL).lower()
            if platform.machine().lower() in ("arm64", "aarch64"):
                found.append("neon")
                for key, label in (
                    ("hw.optional.arm.feat_dotprod: 1", "asimddp"),
                    ("hw.optional.arm.feat_i8mm: 1", "i8mm"),
                    ("hw.optional.arm.feat_bf16: 1", "bf16"),
                    ("hw.optional.arm.feat_fp16: 1", "fp16"),
                ):
                    if key in out:
                        found.append(label)
        except Exception:
            pass
    return tuple(found)


def detect_host() -> HostProfile:
    logical = os.cpu_count() or 2
    if hasattr(os, "sched_getaffinity"):
        try:
            logical = min(logical, len(os.sched_getaffinity(0)))
        except Exception:
            pass
    physical = _detect_physical_cpus(logical)
    cgroup = _read_cgroup_cpu_limit()
    # /proc/cpuinfo lists every host core, so affinity (logical) must cap the physical count too.
    effective = min(logical, physical)
    if cgroup is not None:
        effective = min(effective, cgroup)
    effective = max(1, effective)
    return HostProfile(
        os_name=platform.system().lower(),
        arch=platform.machine().lower(),
        logical_cpus=logical,
        physical_cpus=physical,
        cgroup_cpus=cgroup,
        effective_cpus=effective,
        ram_gb=_detect_ram_gb(),
        isa_flags=_detect_isa_flags(),
    )


def plan_cpu_workers(
    task: str,
    n_items: int,
    profile: HostProfile | None = None,
    workers_override: int | None = None,
    threads_override: int | None = None,
) -> WorkerPlan:
    """
    Choose optimal (workers, threads_per_worker) for 0.6B GGUF models on CPU.

    0.6B autoregressive decode is memory-bandwidth-bound and saturates around
    4 threads per process. Running multiple 4-thread workers in parallel across
    sentence/audio chunks yields ~2-3x higher throughput on 8-16+ vCPU cloud boxes.
    """
    prof = profile or detect_host()
    n_items = max(1, n_items)
    eff = prof.effective_cpus

    # Measured peak RSS per server with the default quants (GB)
    ram_per_worker = 3.0 if task == "tts" else 2.0
    ram_headroom = 1.0
    max_by_ram = max(1, int((prof.ram_gb - ram_headroom) // ram_per_worker))

    if workers_override is not None and threads_override is not None:
        return WorkerPlan(
            workers=max(1, min(workers_override, n_items)),
            threads_per_worker=max(1, threads_override),
            reason="explicit --workers and --threads",
        )

    if threads_override is not None:
        t = max(1, threads_override)
        w = workers_override if workers_override is not None else max(1, min(n_items, eff // t, max_by_ram))
        return WorkerPlan(
            workers=max(1, min(w, n_items)),
            threads_per_worker=t,
            reason=f"explicit threads={t}, auto workers from {eff} eff CPUs / {prof.ram_gb:.1f} GB RAM",
        )

    if workers_override is not None:
        w = max(1, min(workers_override, n_items))
        t = max(1, eff // w)
        return WorkerPlan(
            workers=w,
            threads_per_worker=t,
            reason=f"explicit workers={w}, auto threads={t} from {eff} eff CPUs",
        )

    # Fully automatic "narrow workers, wide parallelism" policy
    # Benchmarks show 4 threads/worker hits the CPU memory-bandwidth sweet spot for 0.6B GGUFs.
    # On 8-12 core hosts, 2 workers x 4 threads beats 3x4 (avoids bus/E-core contention);
    # on 16+ vCPU cloud servers, scale up to 4 workers x 4 threads.
    # On 4 vCPU cloud sandboxes, TTS runs ~1.5x faster as 2x2 than 1x4. ASR gains only on clips of a
    # few seconds: with the ~16 s chunks `transcribe` uses, 2x2 was 0-30% slower on Claude Cloud.
    target_threads = 4 if eff >= 4 else eff
    if task == "tts" and 4 <= eff < 8:
        target_threads = 2
    max_by_cpu = max(1, eff // target_threads)
    bus_cap = 2 if eff <= 12 else 4
    w = max(1, min(n_items, max_by_cpu, max_by_ram, bus_cap))
    t = max(1, min(6, eff // w)) if w == 1 else max(2, min(4, eff // w))
    return WorkerPlan(
        workers=w,
        threads_per_worker=t,
        reason=f"auto ({eff} eff CPUs, {prof.ram_gb:.1f} GB RAM, {n_items} chunks)",
    )
