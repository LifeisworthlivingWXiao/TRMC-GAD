"""Launch a project worker in a Windows AppContainer with no capabilities."""

from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from ctypes import wintypes as wt
import os
import re
from pathlib import Path
import subprocess
import tempfile
import time

PROFILE = "TRMCGAD.Phase1.CP02.Worker"
LPVOID = wt.LPVOID


class StartupInfo(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("reserved", wt.LPWSTR), ("desktop", wt.LPWSTR),
        ("title", wt.LPWSTR), ("x", wt.DWORD), ("y", wt.DWORD),
        ("x_size", wt.DWORD), ("y_size", wt.DWORD), ("x_chars", wt.DWORD),
        ("y_chars", wt.DWORD), ("fill", wt.DWORD), ("flags", wt.DWORD),
        ("show", wt.WORD), ("extra_size", wt.WORD), ("extra", LPVOID),
        ("stdin", wt.HANDLE), ("stdout", wt.HANDLE), ("stderr", wt.HANDLE),
    ]


class StartupInfoEx(ct.Structure):
    _fields_ = [("standard", StartupInfo), ("attributes", LPVOID)]


class ProcessInfo(ct.Structure):
    _fields_ = [
        ("process", wt.HANDLE), ("thread", wt.HANDLE),
        ("pid", wt.DWORD), ("tid", wt.DWORD),
    ]


class SecurityCapabilities(ct.Structure):
    _fields_ = [
        ("sid", LPVOID), ("capabilities", LPVOID), ("count", wt.DWORD),
        ("reserved", wt.DWORD),
    ]


def _function(library, name, result, *args):
    fn = getattr(library, name)
    fn.restype = result
    fn.argtypes = args
    return fn


def _libraries():
    if os.name != "nt":
        raise OSError("Windows AppContainer requires native Windows")
    return tuple(ct.WinDLL(name, use_last_error=True) for name in ("kernel32", "advapi32", "userenv"))


def _sid_string(kernel, security, sid):
    convert = _function(security, "ConvertSidToStringSidW", wt.BOOL, LPVOID, ct.POINTER(wt.LPWSTR))
    free = _function(kernel, "LocalFree", LPVOID, LPVOID)
    value = wt.LPWSTR()
    if not convert(sid, ct.byref(value)):
        raise ct.WinError(ct.get_last_error())
    try:
        return value.value
    finally:
        free(ct.cast(value, LPVOID))


def worker_appcontainer_sid():
    """Return the kernel token's AppContainer SID, or None for an unrestricted process."""
    kernel, security, _ = _libraries()
    current = _function(kernel, "GetCurrentProcess", wt.HANDLE)
    open_token = _function(security, "OpenProcessToken", wt.BOOL, wt.HANDLE, wt.DWORD, ct.POINTER(wt.HANDLE))
    token_info = _function(security, "GetTokenInformation", wt.BOOL, wt.HANDLE, ct.c_int, LPVOID, wt.DWORD, ct.POINTER(wt.DWORD))
    close = _function(kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
    token = wt.HANDLE()
    if not open_token(current(), 0x0008, ct.byref(token)):
        raise ct.WinError(ct.get_last_error())
    try:
        size = wt.DWORD()
        is_container = wt.DWORD()
        if not token_info(token, 29, ct.byref(is_container), ct.sizeof(is_container), ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        if not is_container.value:
            return None
        token_info(token, 31, None, 0, ct.byref(size))
        data = ct.create_string_buffer(size.value)
        if not token_info(token, 31, data, size, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        return _sid_string(kernel, security, ct.cast(data, ct.POINTER(LPVOID))[0])
    finally:
        close(token)


def _profile_sid(userenv):
    create = _function(userenv, "CreateAppContainerProfile", ct.c_long, wt.LPCWSTR, wt.LPCWSTR,
                       wt.LPCWSTR, LPVOID, wt.DWORD, ct.POINTER(LPVOID))
    derive = _function(userenv, "DeriveAppContainerSidFromAppContainerName", ct.c_long,
                       wt.LPCWSTR, ct.POINTER(LPVOID))
    sid = LPVOID()
    result = create(PROFILE, "TRMC-GAD isolated worker", "CP-02 label-free computation", None, 0, ct.byref(sid))
    if result & 0xFFFFFFFF == 0x800700B7:
        result = derive(PROFILE, ct.byref(sid))
    if result < 0:
        raise OSError(f"AppContainer profile error 0x{result & 0xFFFFFFFF:08x}")
    return sid



def appcontainer_identity():
    """Return the stable SID for the project-only worker profile."""
    kernel, security, userenv = _libraries()
    sid = _profile_sid(userenv)
    free_sid = _function(security, "FreeSid", LPVOID, LPVOID)
    try:
        return _sid_string(kernel, security, sid)
    finally:
        free_sid(sid)

def _grant(path, sid, access, inherited=True):
    executable = Path(os.environ["SystemRoot"]) / "System32" / "icacls.exe"
    scope = "(OI)(CI)" if inherited else ""
    subprocess.run([str(executable), str(path), "/grant:r", f"*{sid}:{scope}{access}"],
                   check=True, capture_output=True)


def _environment(work, *, deterministic=False):
    system = {name: os.environ[name] for name in ("SystemRoot", "SystemDrive", "WINDIR") if name in os.environ}
    system.update({
        "PATH": str(Path(system["SystemRoot"]) / "System32"),
        "TEMP": str(work), "TMP": str(work),
        "USERPROFILE": str(work), "APPDATA": str(work), "LOCALAPPDATA": str(work),
        "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8",
    })
    if deterministic:
        system["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return ct.create_unicode_buffer("\0".join(f"{k}={v}" for k, v in sorted(system.items(), key=lambda item: item[0].upper())) + "\0\0")


def launch_worker(project, stage, entrypoint, args=(), timeout_ms=300_000, *, work_key=None, on_tick=None,
                  ram_limit_gib=24.0, resource_guard=None):
    """Grant RX to runtime/source and stage. Keep writes in profile scratch."""
    project, stage, entrypoint = (Path(p).resolve(strict=True) for p in (project, stage, entrypoint))
    runtime = project
    if (project / "V1_3_READONLY.json").is_file():
        runtime = project.parents[1]
    output_roots = [(project / "outputs" / tag).resolve() for tag in ("mvp_v1.2", "mvp_v1.3", "mvp_v2.0", "mvp_v2.1", "mvp_v2.2")]
    if not any(root in stage.parents for root in output_roots) or stage not in entrypoint.parents:
        raise ValueError("Worker and entrypoint must be inside a dedicated MVP output subdirectory")

    kernel, security, userenv = _libraries()
    sid = _profile_sid(userenv)
    free_sid = _function(security, "FreeSid", LPVOID, LPVOID)
    initialize = _function(kernel, "InitializeProcThreadAttributeList", wt.BOOL, LPVOID, wt.DWORD,
                           wt.DWORD, ct.POINTER(ct.c_size_t))
    update = _function(kernel, "UpdateProcThreadAttribute", wt.BOOL, LPVOID, wt.DWORD,
                       ct.c_size_t, LPVOID, ct.c_size_t, LPVOID, LPVOID)
    delete = _function(kernel, "DeleteProcThreadAttributeList", None, LPVOID)
    create = _function(kernel, "CreateProcessW", wt.BOOL, wt.LPCWSTR, wt.LPWSTR, LPVOID,
                       LPVOID, wt.BOOL, wt.DWORD, LPVOID, wt.LPCWSTR,
                       ct.POINTER(StartupInfoEx), ct.POINTER(ProcessInfo))
    wait = _function(kernel, "WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
    close = _function(kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
    exit_status = _function(kernel, "GetExitCodeProcess", wt.BOOL, wt.HANDLE, ct.POINTER(wt.DWORD))
    terminate = _function(kernel, "TerminateProcess", wt.BOOL, wt.HANDLE, wt.UINT)
    try:
        sid_str = _sid_string(kernel, security, sid)
        _grant(project, sid_str, "RX", inherited=False)
        dependencies = ("src", "scripts")
        if runtime == project:
            dependencies = (".python_trmc", ".venv_trmc", *dependencies)
        for name in dependencies:
            _grant(project / name, sid_str, "RX")
        _grant(stage, sid_str, "RX")
        # Windows supplies a low-integrity writable area for this profile.
        # Never change the integrity level of the project or any data directory.
        state = Path(os.environ["LOCALAPPDATA"]) / "Packages" / PROFILE.lower() / "AC" / "Temp"
        if work_key is None:
            work = Path(tempfile.mkdtemp(prefix="trmc_gate_a_", dir=state))
            logs = work
        else:
            if not re.fullmatch(r"(?:gate_b|phase2)_[0-9a-f]{24}", work_key):
                raise ValueError("Invalid persistent worker storage key")
            base = (state.parent / "TRMCGAD").resolve()
            work = base / work_key
            work.mkdir(parents=True, exist_ok=True)
            if work.resolve().parent != base:
                raise ValueError("Persistent AppContainer path escaped the run directory")
            logs = Path(tempfile.mkdtemp(prefix="attempt_", dir=work))
        _grant(work, sid_str, "M")

        size = ct.c_size_t()
        initialize(None, 2, 0, ct.byref(size))
        attributes = ct.create_string_buffer(size.value)
        if not initialize(attributes, 2, 0, ct.byref(size)):
            raise ct.WinError(ct.get_last_error())
        try:
            caps = SecurityCapabilities(sid, None, 0, 0)
            if not update(attributes, 0, 0x20009, ct.byref(caps), ct.sizeof(caps), None, None):
                raise ct.WinError(ct.get_last_error())
            startup = StartupInfoEx()
            startup.standard.cb = ct.sizeof(startup)
            startup.attributes = ct.cast(attributes, LPVOID)
            process = ProcessInfo()
            python = str(runtime / ".venv_trmc" / "Scripts" / "python.exe")
            command = ct.create_unicode_buffer(subprocess.list2cmdline([python, "-B", str(entrypoint), *map(str, args)]))
            env = _environment(work, deterministic=work_key is not None)
            flags = 0x08000000 | 0x00080000 | 0x00000400
            import msvcrt
            with ExitStack() as streams:
                files = [
                    streams.enter_context(open(os.devnull, "rb")),
                    streams.enter_context((logs / "worker_stdout.log").open("wb")),
                    streams.enter_context((logs / "worker_stderr.log").open("wb")),
                ]
                handles = (wt.HANDLE * len(files))(*(msvcrt.get_osfhandle(f.fileno()) for f in files))
                for handle in handles:
                    os.set_handle_inheritable(handle, True)
                    streams.callback(os.set_handle_inheritable, handle, False)
                if not update(attributes, 0, 0x20002, handles, ct.sizeof(handles), None, None):
                    raise ct.WinError(ct.get_last_error())
                startup.standard.flags = 0x00000100
                startup.standard.stdin, startup.standard.stdout, startup.standard.stderr = handles
                if not create(python, command, None, None, True, flags, env, str(work), ct.byref(startup), ct.byref(process)):
                    raise ct.WinError(ct.get_last_error())
            try:
                import psutil
                deadline = time.monotonic() + timeout_ms / 1000 if timeout_ms is not None else float("inf")
                peak_ram = 0.0
                stop_reason = None
                with (logs / "system_ram.csv").open("w", encoding="utf-8") as ram_log:
                    ram_log.write("elapsed_sec,system_used_gib\n")
                    started = time.monotonic()
                    while True:
                        memory = psutil.virtual_memory()
                        used = (memory.total - memory.available) / 2**30
                        peak_ram = max(peak_ram, used)
                        ram_log.write(f"{time.monotonic() - started:.3f},{used:.6f}\n")
                        ram_log.flush()
                        stop_reason = resource_guard(process.pid, memory) if resource_guard else None
                        if stop_reason is None and used >= ram_limit_gib:
                            stop_reason = f"system_ram_over_{ram_limit_gib:g}_gib"
                        if stop_reason is None and time.monotonic() >= deadline:
                            stop_reason = "worker_timeout"
                        if stop_reason:
                            try:
                                for child in psutil.Process(process.pid).children(recursive=True):
                                    try:
                                        child.terminate()
                                    except psutil.NoSuchProcess:
                                        continue
                            except psutil.NoSuchProcess:
                                pass
                            terminate(process.process, 124)
                            wait(process.process, 5000)
                            break
                        if on_tick is not None:
                            on_tick(work, logs, process.pid, peak_ram)
                        status = wait(process.process, 150 if resource_guard else 200 if ram_limit_gib < 24 else 2000)
                        if status == 0:
                            break
                        if status != 258:
                            raise ct.WinError(ct.get_last_error())
                result = wt.DWORD()
                if not exit_status(process.process, ct.byref(result)):
                    raise ct.WinError(ct.get_last_error())
                return {
                    "pid": process.pid, "exit_code": result.value,
                    "expected_appcontainer_sid": sid_str, "work_dir": str(work), "logs_dir": str(logs),
                    "peak_sampled_system_ram_gib": peak_ram, "stop_reason": stop_reason,
                }
            finally:
                close(process.thread)
                close(process.process)
        finally:
            delete(attributes)
    finally:
        free_sid(sid)
