"""Durable single-GPU Phase-2 supervisor and three-hour heartbeat."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil

from scripts.phase2a_baselines import BASELINES, TRACKS, run_baseline
from scripts.phase2a_edge import run_uci
from scripts.phase2a_evaluation import validation_context
from scripts.phase2a_report import inspect_result, model_paths, write_tables
from scripts.phase2a_source import MODES, PROJECT, ROOT, V2_ROOT, run_source
from src.utils.atomic_state import read_json, replace_atomic, write_json

BASE = V2_ROOT
REPORTS = BASE / "supervisor_reports"
UTC8 = timezone(timedelta(hours=8))
HEARTBEAT = 10_800


def now():
    return datetime.now(UTC8)


def memory_used():
    mem = psutil.virtual_memory()
    return (mem.total - mem.available) / 2**30


def process_used_vram(pid):
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ids = {pid}
        try:
            ids.update(child.pid for child in psutil.Process(pid).children(recursive=True))
        except psutil.Error:
            pass
        values = [int(size) for p, size in (line.split(",", 1) for line in query.stdout.splitlines() if "," in line)
                  if p.strip().isdigit() and int(p) in ids and size.strip().isdigit()]
        return round(sum(values) / 1024, 3) if values else None
    except (subprocess.SubprocessError, OSError):
        return None


def old_validation_is_alive():
    for proc in psutil.process_iter(["pid", "cmdline"]):
        args = proc.info["cmdline"] or []
        if args[1:3] == ["-m", "scripts.phase2a_source"]:
            return True
    return False


def validation_tasks():
    tasks = {}
    for track in TRACKS:
        for method in (*MODES, *BASELINES, "因果频次"):
            stage = "Stage 1 Val-only" if method not in MODES or method == "M4" else "Stage 2 Val-only"
            name = f"{track}/{method}/42"
            tasks[name] = {"status": "PENDING", "stage": stage, "track": track, "model": method}
    return tasks


@contextmanager
def exclusive():
    import msvcrt
    with (REPORTS / "supervisor.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


class Supervisor:
    def __init__(self):
        REPORTS.mkdir(parents=True, exist_ok=True)
        self.path = REPORTS / "ledger.json"
        self.state = read_json(self.path) if self.path.exists() else {}
        declared = validation_tasks()
        old = self.state.get("tasks", {})
        self.state.update(
            tasks={key: old.get(key, value) for key, value in declared.items()},
            pid=__import__("os").getpid(), stage="Stage 1 Val-only", supervisor_status="ALIVE",
            pytest_log=(V2_ROOT / "pytest.log").relative_to(PROJECT).as_posix(),
        )
        self.last_sample = 0.0
        self.last_report = time.monotonic()
        self.state["worker"] = None

    def save(self):
        self.state["updated_at"] = now().isoformat(timespec="seconds")
        write_json(self.path, self.state, advisory=True)

    def emit(self, message, *, append=True):
        self.save()
        info = self.state
        subset = [job for job in info["tasks"].values() if job["stage"] == info["stage"]]
        counts = Counter(job["status"] for job in (subset or info["tasks"].values()))
        finished = sum(j["status"] == "DONE" for j in info["tasks"].values())
        stamp = now()
        latest = ROOT / "val_results_registry.json"
        table = read_json(latest) if latest.exists() else []
        values = []
        for task in TRACKS:
            entries = [r for r in table if r["task"] == task and r["model"] == "M4"]
            if entries:
                m = entries[0]["metrics"].get("val") or entries[0]["metrics"].get("uniform")
                values.append(f"{task} {m['auroc']:.4f}/{m['ap']:.5f}")
        pytest = PROJECT / info["pytest_log"]
        last = pytest.read_text(encoding="utf-8-sig", errors="replace").strip().splitlines() if pytest.exists() else []
        py = last[-1] if last else "待完成"
        ram = f"{info.get('peak_ram', memory_used()):.2f}"
        vram = info.get("peak_allocated")
        device = f"{vram:.3f} GiB" if vram is not None else "等隔离 worker 结算"
        current = info["worker"] or {}
        blocked = [j.get("error", "") for j in info["tasks"].values() if j["status"] == "BLOCKED"]
        output = "\n".join([
            f"[{stamp:%Y-%m-%d %H:%M:%S} +08:00] | {info['stage']} ({counts['DONE']}/{sum(counts.values())}) | {info['supervisor_status']}",
            f"已落盘 {finished}/{len(info['tasks'])} 个验证任务，运行中 {counts['RUNNING']}，阻塞 {counts['BLOCKED']}。",
            "M4 Val AUROC/AP " + ("，".join(values) if values else "已冻结回执待汇总"),
            f"资源峰值 RAM {ram} GiB / VRAM allocated {device} | pytest {py}",
            f"活动任务 {current.get('key', info.get('active_key', '无'))}，worker PID {current.get('pid', '待接续')}。",
            ("异常 " + blocked[-1].splitlines()[-1][:230] if blocked else "异常 无已记录的任务失败。"),
            "下一步 " + message,
        ]) + "\n"
        for name in (f"report_{stamp:%Y%m%d_%H%M%S}.md", "latest_3h_report.md"):
            path = REPORTS / name
            temporary = path.with_suffix(".part")
            temporary.write_text(output, encoding="utf8")
            replace_atomic(temporary, path, advisory=True)
        if append:
            summary = PROJECT / "AGENT_STATE.md"
            with summary.open("a", encoding="utf8") as stream:
                stream.write("\n" + output)
        print(output, flush=True)
        self.last_report = time.monotonic()

    def tick(self, work=None, logs=None, pid=None, sampled_peak=None):
        time_tick = time.monotonic()
        used = memory_used()
        self.state["peak_ram"] = max(self.state.get("peak_ram", 0), used, sampled_peak or 0)
        if pid and logs:
            stdout, stderr = logs / "worker_stdout.log", logs / "worker_stderr.log"
            idle = time.time() - max(stdout.stat().st_mtime, stderr.stat().st_mtime)
            # Baseline workers pause at a block/checkpoint boundary. The Windows
            # launcher independently terminates at the hard RAM/time limit.
            if (used > 23 or idle > 45 * 60) and (work / "run/input_identity.json").exists():
                (work / "pause_requested").touch()
            self.state["worker"] = {"pid": pid, "stdout": str(stdout), "stderr": str(stderr),
                                    "key": self.state.get("active_key"), "silent_seconds": int(idle)}
        if time_tick - self.last_sample >= 60:
            if pid:
                self.state["worker"]["nvidia_smi_process_vram_gib"] = process_used_vram(pid)
            self.state["ram_gib"] = used
            self.save()
            self.last_sample = time_tick
        if time_tick - self.last_report >= HEARTBEAT:
            self.emit("从最近的检查点或已冻结评分继续串行验证。")

    def mark(self, track, model, status, **info):
        key = f"{track}/{model}/42"
        self.state["tasks"][key].update(status=status, **info)
        self.state["active_key"] = key
        self.save()

    def publish(self, track, model, context):
        result = inspect_result(track, model, context)
        if result is None:
            raise FileNotFoundError(f"No frozen score receipt for {track}/{model}")
        peak = result.get("peak_vram_allocated_gib")
        if peak is not None:
            self.state["peak_allocated"] = max(self.state.get("peak_allocated", 0), peak)
        self.mark(track, model, "DONE", scores_sha256=result["scores_sha256"],
                  seconds=result["seconds"], peak_ram=result["peak_ram_gib"], peak_allocated=peak)
        write_tables()
        return result

    def run_item(self, track, model, action, context):
        item = self.state["tasks"][f"{track}/{model}/42"]
        if item["status"] == "DONE":
            old = ROOT / track / "seed42" / model / "metrics.json"
            if old.exists():
                record = read_json(old)
                from scripts.evaluate_cp02 import sha256
                if sha256(PROJECT / record["scores"]) == record["scores_sha256"]:
                    return record
        if item.get("failures", 0) >= 3:
            return None
        self.mark(track, model, "RUNNING", started=now().isoformat(timespec="seconds"))
        try:
            action()
            return self.publish(track, model, context)
        except Exception:
            error = traceback.format_exc()
            path = REPORTS / f"{track}_{model}_failure.log"
            with path.open("a", encoding="utf8") as stream:
                stream.write(now().isoformat() + "\n" + error)
            self.mark(track, model, "BLOCKED", error=error[-3500:], failures=item.get("failures", 0) + 1)
            print(error, flush=True)
            return None
        finally:
            self.state["worker"] = None
            self.tick()

    def run(self):
        self.emit("核对既有冻结评分，等待当前隔离 worker 让出 GPU，然后继续六基线 Val-only 队列。")
        while old_validation_is_alive():
            self.tick()
            time.sleep(5)
        # Reuse a completed validation trial. UCI trains each mode once and scores
        # both query tables against identical prefix states.
        contexts = {}
        for track in (TRACKS[2], TRACKS[1], TRACKS[0]):
            context = validation_context(track)
            contexts[track] = context
            try:
                if track == TRACKS[2]:
                    need = [m for m in MODES if not model_paths(track,m)[2].exists()]
                    if need:
                        self.mark(track, need[0], "RUNNING")
                        run_uci(need, on_tick=self.tick)
                else:
                    need = [m for m in MODES[:-1] if not model_paths(track,m)[2].exists()]
                    if need:
                        self.mark(track, need[0], "RUNNING")
                        run_source(track, need, on_tick=self.tick)
            except Exception:
                print(traceback.format_exc(), flush=True)
            for m in ("M4", *MODES[:-1]):
                self.run_item(track, m, lambda: None, context)
        for track in (TRACKS[1], TRACKS[2], TRACKS[0]):
            for method in BASELINES:
                self.run_item(track, method, lambda a=track,b=method: run_baseline(a, b, on_tick=self.tick), contexts[track])
        for track in TRACKS:
            self.mark(track, "因果频次", "DONE")
        records = write_tables()
        from scripts.phase2_release import val_release
        gate = val_release(records, self.state)
        write_json(REPORTS / "phase2_release.json", gate)
        self.state.update(stage="Stage 1–2 Val-only", supervisor_status="DONE")
        self.emit("验证结果已汇总。正式运行按 phase2_release.json 的门禁状态执行。")
        if not gate["passed"]:
            from scripts.audit_paper_numbers import build_registry
            build_registry()
            return

        from scripts.run_phase2_5seed_supervisor import execute_authorized
        from scripts.audit_paper_numbers import build_registry
        from scripts.phase2_sensitivity import run as sensitivity
        from scripts.generate_paper_figures import generate
        from scripts.build_phase2_paper import run as paper_build
        execute_authorized(self)
        if not (BASE / "phase2_formal/test_metrics.json").is_file():
            self.state["supervisor_status"] = "DONE"
            self.emit("正式队列还有未冻结结果，独立评测继续封存。")
            return
        build_registry()
        self.state["stage"] = "Stage 3 Val-only"
        self.emit("执行预注册的 UCI 固定网格，保持正式结果独立。")
        sensitivity(on_tick=self.tick)
        build_registry()
        self.state["stage"] = "Stage 4"
        generate()
        self.emit("论文图表已校验，进入 LaTeX 编译与数字审计。")
        self.state["stage"] = "Stage 5"
        paper_build(only_compile=True)
        self.state["supervisor_status"] = "DONE"
        self.emit("完成稿件编译、指标注册表与数字交叉审计。")


def run_formal():
    from scripts.run_phase2_5seed_supervisor import execute_authorized
    from scripts.phase2_sensitivity import run as sensitivity
    from scripts.build_phase2_paper import run as build_paper

    REPORTS.mkdir(parents=True, exist_ok=True)
    with exclusive():
        supervisor = Supervisor()
        try:
            supervisor.state.update(stage="Stage 1 formal", active_key="prepare", worker=None)
            supervisor.emit("开始准备正式队列的无标签输入。")
            execute_authorized(supervisor)
            supervisor.state.update(stage="Stage 3 Val-only sensitivity", active_key=None, worker=None)
            supervisor.emit("正式评测封存完成，运行预设验证敏感性矩阵。")
            sensitivity(on_tick=supervisor.tick)
            supervisor.state.update(stage="Stage 4–5 paper", active_key=None, worker=None)
            supervisor.emit("汇总冻结结果并编译论文。")
            build_paper()
            supervisor.state.update(supervisor_status="DONE")
            supervisor.emit("正式实验、敏感性扫描和论文审计完成。")
        except Exception:
            supervisor.state.update(supervisor_status="BLOCKED", error=traceback.format_exc())
            supervisor.emit("队列暂停，已保留断点及完整故障日志。")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Read the local heartbeat and worker process state")
    args = parser.parse_args()
    if args.inspect:
        report = REPORTS / "latest_3h_report.md"
        print(report.read_text(encoding="utf8"))
        state = read_json(REPORTS / "ledger.json")
        for pid in (state["pid"], (state.get("worker") or {}).get("pid")):
            if pid:
                print(f"PID {pid} alive={psutil.pid_exists(pid)}")
        return
    REPORTS.mkdir(parents=True, exist_ok=True)
    with exclusive():
        Supervisor().run()


if __name__ == "__main__":
    if sys.argv[1:] == ["--formal-v21"]:
        run_formal()
    else:
        main()
