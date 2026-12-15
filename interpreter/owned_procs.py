"""Servers this process starts never outlive it, and can be stopped earlier.

llama-server (ASR and the local LLM) is started on demand by the interpreter. When the
interpreter exits the servers must go too, or they keep holding GPU memory - but only
the ones started here: a server that was already running (another project, one
started by hand) is never touched, because it is never passed to own().

On Windows the children are put in a Job Object with KILL_ON_JOB_CLOSE. The
job handle is held for the life of this process and closed by the OS when the
process ends, however it ends - normal exit, crash, or a force-kill from Task
Manager (atexit runs in none of the last two). Any processes they
start themselves are created inside the job and die with it.

The stop button uses stop_owned(): it ends the whole job, so anything the servers
started goes too, and refuses new servers until allow_start(). A
worker still stuck in a model request would otherwise restart its server.
"""
from __future__ import annotations

import atexit
import subprocess
import sys
import threading

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

_lock = threading.Lock()
_job = None  # Windows job handle, created on first own(); intentionally never closed
_procs: tuple[subprocess.Popen, ...] = ()  # servers owned and not yet seen to exit
_stopped = False  # True between stop_owned() and allow_start()
_generation = 0  # bumped by allow_start(); see generation()

STOP_WAIT_S = 5.0  # per server: the next start must not find a dying one "healthy"


def _create_job():
    import ctypes
    from ctypes import wintypes

    class IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL

    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(
        job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return k32, job


def own(proc: subprocess.Popen) -> bool:
    """Tie `proc` to this process's lifetime. True when the OS guarantees it
    (job object); False when only a best-effort atexit terminate is in place,
    or when the servers were stopped meanwhile and `proc` was ended at once."""
    global _job, _procs
    with _lock:  # held throughout: stop_owned() sees `proc` fully owned or not at all
        if _stopped:
            _terminate_quietly(proc)
            return False
        _procs = (*_procs, proc)  # _terminate_all() ends it on a normal exit
        if sys.platform != "win32":
            return False
        try:
            if _job is None:
                _job = _create_job()
            k32, job = _job
            return bool(k32.AssignProcessToJobObject(job, int(proc._handle)))
        except OSError:
            return False


def generation() -> int:
    """Which start this is: allow_start() moves it on. A model client records it
    when created, so one left over from an earlier session can't start servers."""
    return _generation


def may_start(gen: int | None = None) -> bool:
    """False after stop_owned(), until allow_start(); with `gen`, also False
    for a client created before the latest allow_start()."""
    return not _stopped and (gen is None or gen == _generation)


def allow_start() -> int:
    """A new session is starting: servers may be started again. Returns the
    new generation; clients from before it stay refused."""
    global _stopped, _generation
    with _lock:
        _stopped = False
        _generation += 1
        return _generation


@atexit.register
def _terminate_all() -> None:
    """Graceful path on a normal exit (the job object covers the rest)."""
    for proc in _procs:
        _terminate_quietly(proc)


def stop_owned() -> bool:
    """Stop every server started here, with any child processes, and
    refuse new ones until allow_start(). Servers that were already running are
    not touched. True when all of them have exited."""
    global _procs, _stopped
    with _lock:
        _stopped = True
        procs = _procs
        if procs and _job is not None:
            k32, job = _job
            k32.TerminateJobObject(job, 1)  # the job itself stays usable
        for proc in procs:  # not in the job (assignment failed, not Windows)
            _terminate_quietly(proc)
        # Any still alive stay listed, so the next stop tries them again.
        _procs = tuple(p for p in procs if not _exited(p))
        return not _procs


def _exited(proc: subprocess.Popen) -> bool:
    try:
        proc.wait(STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        return False
    return True


def _terminate_quietly(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
    except OSError:
        pass
