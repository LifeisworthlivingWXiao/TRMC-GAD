"""Hardware, OS/WSL2, CUDA/BF16, RAM, Disk, and PyTorch/PyG compatibility probe.

Strictly read-only: never modifies system environment, never downloads data,
and never silently downgrades precision (e.g., BF16 -> FP32).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

GIB = 1024 ** 3


def _read_proc_meminfo() -> Dict[str, int]:
    info: Dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[key] = int(val_parts[0]) * 1024  # kB -> bytes
    return info


def get_process_rss_bytes() -> Optional[int]:
    """Return current process RSS in bytes using psutil or /proc/self/status."""
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    return None


def get_process_tree_rss_bytes() -> Optional[int]:
    """Return RSS of current process plus child processes when psutil is available."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return int(total)
    except Exception:
        return get_process_rss_bytes()


def _detect_wsl2() -> bool:
    rel = platform.release().lower()
    if "microsoft" in rel or "wsl" in rel:
        return True
    proc_ver = Path("/proc/version")
    if proc_ver.exists():
        txt = proc_ver.read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in txt or "wsl" in txt
    return False


def _query_nvidia_smi() -> Dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
        gpus = []
        for line in out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5:
                gpus.append(
                    {
                        "name": cols[0],
                        "driver_version": cols[1],
                        "memory_total_mib": float(cols[2]),
                        "memory_free_mib": float(cols[3]),
                        "memory_used_mib": float(cols[4]),
                    }
                )
        return {"available": True, "gpus": gpus}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _bf16_numerical_preflight(torch_mod: Any, device: str) -> Dict[str, Any]:
    """Run a small deterministic BF16 matmul/autocast + FP32 cosine sanity check."""
    if not torch_mod.cuda.is_available():
        return {"ran": False, "passed": False, "reason": "CUDA unavailable"}
    if not torch_mod.cuda.is_bf16_supported():
        return {"ran": False, "passed": False, "reason": "torch.cuda.is_bf16_supported() is False"}
    try:
        g = torch_mod.Generator(device="cpu").manual_seed(42)
        x = torch_mod.randn(64, 64, generator=g).to(device)
        w = torch_mod.randn(64, 64, generator=g).to(device)
        with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.bfloat16):
            y_bf16 = x @ w
        y_fp32 = x.float() @ w.float()
        max_abs_diff = float((y_bf16.float() - y_fp32).abs().max().item())
        finite = bool(torch_mod.isfinite(y_bf16).all().item())
        passed = finite and max_abs_diff < 0.25
        return {
            "ran": True,
            "passed": passed,
            "finite": finite,
            "max_abs_diff_vs_fp32": max_abs_diff,
        }
    except Exception as exc:
        return {"ran": True, "passed": False, "reason": str(exc)}


def probe_environment(
    check_path: str = ".",
    device: str = "cuda:0",
    vram_target_gib: float = 6.3,
    ram_target_gib: float = 24.0,
    min_disk_free_gb: float = 200.0,
) -> Dict[str, Any]:
    """Collect full hardware, OS, package, CUDA/BF16, RAM, and disk diagnostics."""
    du = shutil.disk_usage(check_path)
    disk_free_gb = du.free / 1e9
    disk_total_gb = du.total / 1e9

    mem_total_gib: Optional[float] = None
    mem_avail_gib: Optional[float] = None
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        mem_total_gib = vm.total / GIB
        mem_avail_gib = vm.available / GIB
    except Exception:
        mi = _read_proc_meminfo()
        if "MemTotal" in mi:
            mem_total_gib = mi["MemTotal"] / GIB
        if "MemAvailable" in mi:
            mem_avail_gib = mi["MemAvailable"] / GIB

    pkgs: Dict[str, Optional[str]] = {}
    for name in [
        "torch",
        "torch_geometric",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "sklearn",
        "yaml",
        "psutil",
        "pytest",
    ]:
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pkgs[name] = None

    cuda_info: Dict[str, Any] = {
        "torch_installed": pkgs["torch"] is not None,
        "cuda_available": False,
        "cuda_version": None,
        "bf16_supported": False,
        "bf16_preflight": {"ran": False, "passed": False},
        "device_name": None,
        "total_vram_gib": None,
        "free_vram_gib": None,
    }
    if pkgs["torch"] is not None:
        import torch  # type: ignore

        cuda_info["cuda_version"] = torch.version.cuda
        cuda_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            dev_idx = 0
            if ":" in device:
                try:
                    dev_idx = int(device.split(":")[1])
                except ValueError:
                    dev_idx = 0
            props = torch.cuda.get_device_properties(dev_idx)
            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            cuda_info["device_name"] = props.name
            cuda_info["total_vram_gib"] = round(total_b / GIB, 4)
            cuda_info["free_vram_gib"] = round(free_b / GIB, 4)
            cuda_info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            cuda_info["bf16_preflight"] = _bf16_numerical_preflight(torch, device)

    blockers = []
    if not pkgs["torch"]:
        blockers.append("PyTorch is not installed.")
    if not cuda_info["cuda_available"]:
        blockers.append("CUDA GPU is not available (required for Gate A GPU preflight and Gate B).")
    elif not cuda_info["bf16_supported"] or not cuda_info["bf16_preflight"].get("passed", False):
        blockers.append(
            "BF16 not supported or failed numerical preflight; per contract, do NOT silently switch to FP32 without researcher approval."
        )
    if cuda_info["free_vram_gib"] is not None and cuda_info["free_vram_gib"] < vram_target_gib:
        blockers.append(
            f"Free VRAM ({cuda_info['free_vram_gib']:.2f} GiB) is below budget ({vram_target_gib:.2f} GiB)."
        )
    if mem_avail_gib is not None and mem_avail_gib < 8.0:
        blockers.append(f"Available system RAM ({mem_avail_gib:.2f} GiB) is dangerously low.")
    if disk_free_gb < min_disk_free_gb:
        blockers.append(
            f"Free disk space ({disk_free_gb:.2f} GB) is below contract threshold ({min_disk_free_gb:.1f} GB)."
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "is_wsl2": _detect_wsl2(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gib": round(mem_total_gib, 4) if mem_total_gib is not None else None,
        "ram_available_gib": round(mem_avail_gib, 4) if mem_avail_gib is not None else None,
        "ram_target_gib": ram_target_gib,
        "process_rss_mib": round((get_process_rss_bytes() or 0) / (1024 ** 2), 2),
        "disk_path": str(Path(check_path).resolve()),
        "disk_total_gb": round(disk_total_gb, 2),
        "disk_free_gb": round(disk_free_gb, 2),
        "min_disk_free_gb": min_disk_free_gb,
        "packages": pkgs,
        "cuda": cuda_info,
        "nvidia_smi": _query_nvidia_smi(),
        "vram_target_gib": vram_target_gib,
        "gate_a_env_ready": len(blockers) == 0,
        "blockers": blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TRMC-GAD hardware & environment probe")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vram-target-gib", type=float, default=6.3)
    parser.add_argument("--ram-target-gib", type=float, default=24.0)
    parser.add_argument("--min-disk-free-gb", type=float, default=200.0)
    args = parser.parse_args()

    report = probe_environment(
        device=args.device,
        vram_target_gib=args.vram_target_gib,
        ram_target_gib=args.ram_target_gib,
        min_disk_free_gb=args.min_disk_free_gb,
    )
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
