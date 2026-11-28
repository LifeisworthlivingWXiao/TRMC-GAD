"""Round 5 memory and provenance gate.

Replaces the fragile absolute 18.5 GiB host-RAM preflight with the three-way
gate that is empirically valid on this laptop:

  * process peak RSS  <= 4.5 GiB,
  * host delta RAM    <= 4.0 GiB over the pre-launch baseline,
  * available RAM     >= 2.5 GiB at every sample.

Each experiment is launched as its own isolated child process; the OS reclaims
its memory when the child exits, so consecutive experiments cannot accumulate.
GPU budget: 8.19 GiB total, ~3.86 GiB used by desktop apps -> <= 3.5 GiB for
training. An OOM may only be answered by a smaller micro-batch, gradient
accumulation or AMP, never by shrinking negative pools, history length or
windows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.causal_val_memory_gate import MemoryWatch  # noqa: E402
from scripts.evaluate_cp02 import sha256  # noqa: E402
from scripts.phase2a_source import PROJECT, load_json  # noqa: E402
from scripts.windows_appcontainer import launch_worker  # noqa: E402
from src.utils.atomic_state import write_json  # noqa: E402

BRANCH = Path(__file__).resolve().parents[1]
REPO = BRANCH.parents[1]
PINS = REPO / "research/round4_freeze/PINS.json"
CUDA_BUDGET_GIB = 3.5


def verify_pin(path: Path, key: str) -> None:
    """The file must match the frozen pin recorded under its exact repository key."""
    pins = {Path(k).as_posix(): v for k, v in load_json(PINS)["inputs"].items()}
    pinned = pins.get(Path(key).as_posix())
    if pinned is None:
        raise ValueError(f"No frozen pin recorded for {key}")
    if sha256(path) != pinned:
        raise ValueError(f"Input diverges from the frozen pin: {key}")


def run_isolated(folder: Path, entry: Path, *, timeout_ms: int = 300_000,
                 cuda_budget_gib: float = CUDA_BUDGET_GIB) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    watch = MemoryWatch()
    launch = launch_worker(PROJECT, folder, entry, timeout_ms=timeout_ms, ram_limit_gib=float("inf"),
                           resource_guard=lambda pid, memory: watch.observe(pid, memory))
    launch["memory"] = watch.report()
    write_json(folder / "launch.json", launch)
    if launch["exit_code"] or launch["stop_reason"]:
        log = Path(launch["logs_dir"]) / "worker_stderr.log"
        raise RuntimeError(f"Worker failed: {launch['stop_reason']} "
                           f"{log.read_text(encoding='utf8', errors='replace')[-2200:]}")
    work = Path(launch["work_dir"])
    receipt = load_json(work / "worker_receipt.json")
    if max(receipt["allocated_gib"], receipt["reserved_gib"]) >= cuda_budget_gib:
        raise RuntimeError(f"CUDA footprint {receipt['reserved_gib']:.2f} GiB exceeds the "
                           f"{cuda_budget_gib} GiB training budget")
    return {"launch": launch, "receipt": receipt, "work": work}


def main() -> None:
    folder = Path(sys.argv[1])
    entry = folder / "entry.py"
    print(json.dumps(run_isolated(folder, entry, timeout_ms=900_000), indent=2, default=str)[:2000])


if __name__ == "__main__":
    main()
