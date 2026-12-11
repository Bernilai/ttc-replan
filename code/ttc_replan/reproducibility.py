"""Reproducibility metadata helpers shared by experiment runners."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Sequence


def _git(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )


def process_memory_snapshot(pid: int | None = None) -> dict[str, Any]:
    """Return process RSS / peak memory fields for ``run_manifest.json``.

    Field meanings (Windows-focused; Linux/macOS filled when available):

    - ``memory_rss_bytes``: current resident set size of this process.
    - ``memory_peak_rss_bytes``: peak RSS observed for this process
      (Windows: ``PeakWorkingSetSize``; Linux: ``VmHWM`` from ``/proc``;
      else ``null`` when the platform does not expose a peak).
    - ``memory_rss_mib`` / ``memory_peak_rss_mib``: same values in MiB
      (bytes / 1024**2), rounded to three decimals, or ``null``.
    - ``memory_source``: ``psutil``, ``windows_psapi``, ``linux_proc``,
      or ``unavailable``.
    - ``memory_note``: human-readable caveat (worker children are not
      summed; this is the writer process only unless a runner aggregates).

    These fields are additive for new runs. Historical manifests without
    them remain valid.
    """

    target_pid = int(pid if pid is not None else os.getpid())
    note = (
        "RSS/peak for the manifest-writing process only; parallel worker "
        "children are not included unless the runner aggregates them."
    )
    empty = {
        "memory_rss_bytes": None,
        "memory_peak_rss_bytes": None,
        "memory_rss_mib": None,
        "memory_peak_rss_mib": None,
        "memory_source": "unavailable",
        "memory_note": note,
    }

    def _mib(value: int | None) -> float | None:
        if value is None:
            return None
        return round(float(value) / (1024.0 ** 2), 3)

    try:
        import psutil  # type: ignore

        proc = psutil.Process(target_pid)
        rss = int(proc.memory_info().rss)
        peak: int | None = None
        # Windows exposes peak via memory_full_info / PeakWorkingSetSize.
        try:
            full = proc.memory_full_info()
            peak_attr = getattr(full, "peak_wset", None)
            if peak_attr is None:
                peak_attr = getattr(full, "peak_rss", None)
            if peak_attr is not None:
                peak = int(peak_attr)
        except (AttributeError, psutil.Error, OSError):
            peak = None
        if peak is None and os.name == "nt":
            peak = _windows_peak_working_set(target_pid)
        if peak is None and Path("/proc").exists():
            peak = _linux_peak_rss_bytes(target_pid)
        return {
            "memory_rss_bytes": rss,
            "memory_peak_rss_bytes": peak,
            "memory_rss_mib": _mib(rss),
            "memory_peak_rss_mib": _mib(peak),
            "memory_source": "psutil",
            "memory_note": note,
        }
    except Exception:
        pass

    if os.name == "nt":
        rss = _windows_working_set(target_pid)
        peak = _windows_peak_working_set(target_pid)
        if rss is not None or peak is not None:
            return {
                "memory_rss_bytes": rss,
                "memory_peak_rss_bytes": peak,
                "memory_rss_mib": _mib(rss),
                "memory_peak_rss_mib": _mib(peak),
                "memory_source": "windows_psapi",
                "memory_note": note,
            }

    if Path("/proc").exists():
        rss = _linux_rss_bytes(target_pid)
        peak = _linux_peak_rss_bytes(target_pid)
        if rss is not None or peak is not None:
            return {
                "memory_rss_bytes": rss,
                "memory_peak_rss_bytes": peak,
                "memory_rss_mib": _mib(rss),
                "memory_peak_rss_mib": _mib(peak),
                "memory_source": "linux_proc",
                "memory_note": note,
            }

    return empty


def _windows_working_set(pid: int) -> int | None:
    info = _windows_process_memory_counters(pid)
    return None if info is None else int(info["WorkingSetSize"])


def _windows_peak_working_set(pid: int) -> int | None:
    info = _windows_process_memory_counters(pid)
    return None if info is None else int(info["PeakWorkingSetSize"])


def _windows_process_memory_counters(pid: int) -> dict[str, int] | None:
    """Read PROCESS_MEMORY_COUNTERS via Win32 PSAPI (no psutil required)."""

    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    get_counters = psapi.GetProcessMemoryInfo
    get_counters.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    get_counters.restype = wintypes.BOOL

    handle = open_process(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return None
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if not get_counters(handle, ctypes.byref(counters), counters.cb):
            return None
        return {
            "WorkingSetSize": int(counters.WorkingSetSize),
            "PeakWorkingSetSize": int(counters.PeakWorkingSetSize),
        }
    finally:
        close_handle(handle)


def _linux_rss_bytes(pid: int) -> int | None:
    path = Path(f"/proc/{pid}/statm")
    try:
        pages = int(path.read_text(encoding="utf-8").split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None


def _linux_peak_rss_bytes(pid: int) -> int | None:
    path = Path(f"/proc/{pid}/status")
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                # Value is in kB.
                return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        return None
    return None


def path_is_ignored(root: Path, relative: str, ignore_paths: Sequence[Path]) -> bool:
    """Return whether a repo-relative path is the ignored path or inside it."""

    candidate = (root / relative).resolve()
    for prefix in ignore_paths:
        resolved = prefix.resolve()
        if candidate == resolved or resolved in candidate.parents:
            return True
    return False


def _porcelain_path(line: str) -> str:
    payload = line[3:] if len(line) >= 4 else line
    if " -> " in payload:
        payload = payload.split(" -> ", 1)[1]
    if len(payload) >= 2 and payload[0] == '"' and payload[-1] == '"':
        payload = payload[1:-1].encode("utf-8").decode("unicode_escape")
    return payload


def git_state(
    root: Path, *, ignore_paths: Sequence[Path] = ()
) -> dict[str, Any]:
    """Return Git revision metadata, including a graceful unborn-HEAD state.

    ``ignore_paths`` drops the active run directory and its pointer file so
    artifacts written by the run itself do not mark a clean source tree dirty.
    """

    inside = _git(root, "rev-parse", "--is-inside-work-tree")
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return {
            "git_initialized": False,
            "git_revision": None,
            "git_tag": None,
            "git_dirty": None,
            "git_note": "The experiment directory is not a Git work tree.",
        }

    revision_result = _git(root, "rev-parse", "--verify", "HEAD")
    revision = (
        revision_result.stdout.strip() if revision_result.returncode == 0 else None
    )
    status_result = _git(root, "status", "--porcelain", "--untracked-files=normal")
    if status_result.returncode != 0:
        dirty = None
    else:
        dirty_lines = [
            line
            for line in status_result.stdout.splitlines()
            if line.strip()
            and not path_is_ignored(root, _porcelain_path(line), ignore_paths)
        ]
        dirty = bool(dirty_lines)
    tag = None
    if revision is not None:
        tag_result = _git(root, "tag", "--points-at", "HEAD")
        tags = sorted(line for line in tag_result.stdout.splitlines() if line)
        tag = tags[0] if tags else None

    if revision is None:
        note = (
            "Git is initialized but HEAD is unborn. Commit and tag the frozen "
            "inputs before a canonical run."
        )
    elif dirty:
        note = "HEAD exists, but tracked or untracked working-tree changes are present."
    else:
        note = "Git revision captured from a clean working tree."
    return {
        "git_initialized": True,
        "git_revision": revision,
        "git_tag": tag,
        "git_dirty": dirty,
        "git_note": note,
    }
