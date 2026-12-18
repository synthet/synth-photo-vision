"""Keep a large local model from using up this PC's memory. Windows only.

Without a limit, a model that does not fit the GPU spills into system memory, and other programs crash. A script calls
guard() before it loads a model, and cap_torch() too if it uses PyTorch. Any other program can be started through it:

    python -m training.memory_guard -- data/open_models/llama_b13394/llama-server.exe -m model.gguf

The process and everything it starts share one memory limit, which also counts the GPU memory they use. Loading is
refused when too little memory is free, or while another guarded model runs anywhere on this PC. When the process
ends, so does everything it started. A process that is already guarded keeps its limit. The guard supports one GPU.
"""
import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys

GB = 2**30
MEMORY_GB = 9  # system and GPU memory together, for the process and all it starts
MIN_FREE_GB = 13  # the limit above plus room for other programs
GPU_GB = 7  # must be free on the GPU; PyTorch may allocate 1 GB less, because CUDA itself needs some
JOB_NAME = "synth-photo-vision-large-model"  # in the Global namespace, so the rule holds across logon sessions
JOB_MEMORY, KILL_ON_CLOSE, EXTENDED_LIMITS, ALREADY_EXISTS, JOB_QUERY = 0x200, 0x2000, 9, 183, 4


class _Basic(ctypes.Structure):
    _fields_ = [("times", ctypes.c_int64*2), ("flags", wintypes.DWORD), ("working_set", ctypes.c_size_t*2),
                ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD*2)]


class _Limits(ctypes.Structure):
    _fields_ = [("basic", _Basic), ("io", ctypes.c_uint64*6), ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class _Performance(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("commit_total", ctypes.c_size_t), ("commit_limit", ctypes.c_size_t),
                ("commit_peak", ctypes.c_size_t), ("physical", ctypes.c_size_t*3), ("kernel", ctypes.c_size_t*3),
                ("page", ctypes.c_size_t), ("counts", wintypes.DWORD*3)]


def _windows():
    if sys.platform != "win32":
        raise RuntimeError("the memory guard needs Windows")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = api.OpenJobObjectW.restype = api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    api.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.QueryInformationJobObject.argtypes = [*api.SetInformationJobObject.argtypes, ctypes.c_void_p]
    return api


def free_commit():
    """Bytes that all programs together can still reserve, from RAM and page file."""
    _windows()
    info = _Performance(size=ctypes.sizeof(_Performance))
    if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(info), info.size):
        raise OSError("Windows did not report its free memory")
    return (info.commit_limit-info.commit_total)*info.page


def free_gpu():
    try:
        reply = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True)
        free = [int(line) for line in reply.stdout.split()]
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"model not loaded: the free GPU memory could not be read ({error})") from error
    if len(free) != 1:
        raise RuntimeError(f"model not loaded: the guard supports one GPU; nvidia-smi lists {len(free)}")
    return free[0]*2**20


def _held(api, name):
    """The existing guard of that name, or None."""
    return api.OpenJobObjectW(JOB_QUERY, False, "Global\\"+name) or None


def guard(memory_gb=MEMORY_GB, min_free_gb=MIN_FREE_GB, gpu_gb=GPU_GB, name=JOB_NAME):
    """Check free memory, then limit this process and its children. Returns a function that gives the most
    memory asked for at once in bytes, including requests that Windows refused."""
    api = _windows()
    job = _held(api, name)
    if job:
        inside = wintypes.BOOL()
        if api.IsProcessInJob(api.GetCurrentProcess(), job, ctypes.byref(inside)) and inside:
            print("this process is already guarded and keeps its limit", flush=True)
            return _peak(api, job)
        api.CloseHandle(job)
        raise RuntimeError("model not loaded: another guarded model is still running")
    for what, read, needed in (("system", free_commit, min_free_gb), ("GPU", free_gpu, gpu_gb)):
        free = read()
        print(f"free {what} memory: {free/GB:.1f} GB, minimum {needed} GB", flush=True)
        if free < needed*GB:
            raise MemoryError(f"model not loaded: {free/GB:.1f} GB {what} memory is free, {needed} GB is needed")
    job = api.CreateJobObjectW(None, "Global\\"+name)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == ALREADY_EXISTS:
        api.CloseHandle(job)
        raise RuntimeError("model not loaded: another guarded model is still running")
    limits = _Limits(job_memory=int(memory_gb*GB))
    limits.basic.flags = JOB_MEMORY | KILL_ON_CLOSE
    if not (api.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits))
            and api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
    return _peak(api, job)  # the job handle stays open on purpose: Windows ends the children when this process ends


def _peak(api, job):
    def peak():
        now = _Limits()
        if not api.QueryInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(now), ctypes.sizeof(now), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return now.peak_job
    return peak


def cap_torch(gpu_gb=GPU_GB-1):
    """Make PyTorch raise its out-of-memory error at this size instead of spilling into system memory."""
    import torch

    torch.cuda.set_per_process_memory_fraction(gpu_gb*GB/torch.cuda.get_device_properties(0).total_memory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory-gb", type=float, default=MEMORY_GB)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    parser.add_argument("--gpu-gb", type=float, default=GPU_GB)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args(argv)
    try:
        peak = guard(args.memory_gb, args.min_free_gb, args.gpu_gb)
    except (MemoryError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    program, *rest = args.command
    code = subprocess.run([str(Path(program)), *rest]).returncode  # Windows needs backslashes in a relative path
    asked = peak()
    print(f"exit code {code}, asked for up to {asked/GB:.1f} GB, {args.memory_gb:g} GB allowed", flush=True)
    if asked > args.memory_gb*GB:
        print(f"the command asked for more than the {args.memory_gb:g} GB memory limit", file=sys.stderr, flush=True)
    sys.exit(code - 2**32 if code >= 2**31 else code)  # Windows reports a crash as a large unsigned code


if __name__ == "__main__":
    main()
