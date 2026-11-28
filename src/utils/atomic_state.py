"""Atomic checkpoint and best-effort status publication on Windows."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time


def replace_atomic(temporary: Path, destination: Path, *, advisory: bool = False) -> bool:
    for attempt in range(11):
        try:
            os.replace(temporary, destination)
            return True
        except OSError as error:
            retryable = isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32)
            if retryable and attempt < 10:
                time.sleep(min(0.04 * 2**attempt, 0.65))
                continue
            if not advisory:
                raise
            logging.warning("Status update deferred for %s: %s", destination, error)
            return False


def write_json(path: Path, contents, *, advisory: bool = False) -> bool:
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        temporary.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return replace_atomic(temporary, path, advisory=advisory)
    except OSError as error:
        if not advisory:
            raise
        logging.warning("Cannot stage status update for %s: %s", path, error)
        return False


def read_json(path: Path):
    if os.name != "nt":
        return json.loads(path.read_text(encoding="utf-8-sig"))

    # Share deletion as well as reading/writing so our observer never prevents
    # MoveFileEx/os.replace from publishing a newer version of the same path.
    import ctypes as ct
    from ctypes import wintypes as wt
    import msvcrt

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create_file = kernel.CreateFileW
    create_file.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
    create_file.restype = wt.HANDLE
    handle = create_file(str(path), 0x80000000, 0x00000007, None, 3, 0x80, None)
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, "r", encoding="utf-8-sig") as stream:
        return json.load(stream)
