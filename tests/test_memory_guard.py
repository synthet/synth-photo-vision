"""The guard limits a whole process tree, so each case runs in its own process with small numbers and no GPU."""
import functools
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import pytest

from training import memory_guard

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
SETUP = """
import subprocess, sys
from training import memory_guard as m
m.free_gpu = lambda: 8*m.GB
peak = m.guard(memory_gb=.3, min_free_gb=.1, name={name!r})
"""
HOG = "x = bytearray(600*2**20)"


def start(code, name):
    return subprocess.Popen([sys.executable, "-c", SETUP.format(name=name)+code], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


@pytest.fixture
def name():
    return f"memory-guard-test-{uuid.uuid4()}"


@windows
@pytest.mark.parametrize("system, gpu, reason", [(12, 8, "12.0 GB system"), (20, 3, "3.0 GB GPU")])
def test_refuses_when_too_little_memory_is_free(monkeypatch, capsys, name, system, gpu, reason):
    monkeypatch.setattr(memory_guard, "free_commit", lambda: system*memory_guard.GB)
    monkeypatch.setattr(memory_guard, "free_gpu", lambda: gpu*memory_guard.GB)
    with pytest.raises(MemoryError, match=f"{reason} memory is free"):
        memory_guard.guard(name=name)
    assert f"free system memory: {system}.0 GB, minimum 13 GB" in capsys.readouterr().out
    assert memory_guard._held(memory_guard._windows(), name) is None, "a refused guard left its limit behind"


@windows
def test_missing_nvidia_smi_is_one_clear_line(monkeypatch, capsys, name):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setattr(memory_guard, "free_commit", lambda: 20*memory_guard.GB)
    monkeypatch.setattr(memory_guard.subprocess, "run", missing)
    monkeypatch.setattr(memory_guard, "guard", functools.partial(memory_guard.guard, name=name))
    with pytest.raises(SystemExit) as stop:
        memory_guard.main(["--", "python", "-c", "pass"])
    out, error = capsys.readouterr()
    assert stop.value.code == 2 and "free system memory: 20.0 GB" in out
    assert error.strip().count("\n") == 0 and "GPU memory could not be read" in error and "Traceback" not in error


@pytest.mark.parametrize("listed, result", [("7000\n", 7000*2**20),
                                            ("7000\n8000\n", "supports one GPU; nvidia-smi lists 2")])
def test_free_gpu_reads_the_only_gpu(monkeypatch, listed, result):
    monkeypatch.setattr(memory_guard.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, listed))
    if isinstance(result, int):
        assert memory_guard.free_gpu() == result
    else:
        with pytest.raises(RuntimeError, match=result):
            memory_guard.free_gpu()


@windows
def test_free_commit_is_a_plausible_size():
    assert 0 < memory_guard.free_commit() < 2**50


@windows
def test_process_over_the_limit_fails(name):
    _, error = (process := start(HOG, name)).communicate(timeout=60)
    assert process.returncode == 1 and "MemoryError" in error


@windows
def test_limit_covers_child_processes(name):
    code = f"r = subprocess.run([sys.executable, '-c', {HOG!r}], capture_output=True, text=True)\n"
    code += "print('child', r.returncode, 'MemoryError' in r.stderr, peak() > .3*m.GB)"
    out, error = start(code, name).communicate(timeout=60)
    assert "child 1 True True" in out, error


@windows
def test_command_line_starts_a_relative_path_and_explains_the_failure(name):
    python = Path(sys.executable)
    code = (f"import functools\nfrom training import memory_guard as m\nm.free_gpu = lambda: 8*m.GB\n"
            f"m.guard = functools.partial(m.guard, name={name!r})\n"
            f"m.main(['--memory-gb', '.3', '--min-free-gb', '.1', '--',\n"
            f"        '{python.parent.name}/{python.name}', '-c', {HOG!r}])")
    root = str(Path(memory_guard.__file__).parents[1])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=python.parent.parent,
                            env=dict(os.environ, PYTHONPATH=root), timeout=60)
    assert result.returncode == 1 and "MemoryError" in result.stderr
    assert "asked for more than the 0.3 GB memory limit" in result.stderr and "0.3 GB allowed" in result.stdout


@windows
@pytest.mark.parametrize("child, code", [(5, 5), (-1073741819, 3221225477)])  # the second is a Windows crash
def test_command_exit_code_is_passed_on_without_blaming_memory(name, child, code):
    run = (f"import functools, sys\nfrom training import memory_guard as m\nm.free_gpu = lambda: 8*m.GB\n"
           f"m.guard = functools.partial(m.guard, name={name!r})\n"
           f"m.main(['--min-free-gb', '.1', '--', sys.executable, '-c', 'import os; os._exit({child})'])")
    result = subprocess.run([sys.executable, "-c", run], capture_output=True, text=True, timeout=60)
    assert result.returncode == code and "memory limit" not in result.stderr


@windows
def test_second_model_is_refused_until_the_first_process_has_ended(name):
    first = start("import time; print('ready', flush=True); time.sleep(60)", name)
    try:
        while "ready" not in first.stdout.readline():
            assert first.poll() is None
        second = start("print('loaded')", name)
        out, error = second.communicate(timeout=60)
        assert second.returncode == 1 and "loaded" not in out and "another guarded model is still running" in error
    finally:
        first.kill()
        first.communicate()
    out, error = start("print('loaded')", name).communicate(timeout=60)
    assert "loaded" in out, error


@windows
def test_an_already_guarded_process_is_told_so(name):
    code = "again = m.guard(memory_gb=5, name={name!r})\nprint('nested', again() == peak())".format(name=name)
    out, error = start(code, name).communicate(timeout=60)
    assert "already guarded" in out and "nested True" in out, error


@windows
def test_children_end_with_the_process(name, tmp_path):
    beat = tmp_path/"beat"
    child = f"import time\nwhile True:\n    open({str(beat)!r}, 'a').write('x'); time.sleep(.05)"
    code = f"import time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(60)"
    process = start(code, name)
    for _ in range(200):
        if beat.exists() and beat.stat().st_size:
            break
        time.sleep(.05)
    process.kill()
    process.communicate()
    time.sleep(.5)
    size = beat.stat().st_size
    time.sleep(.5)
    assert size and beat.stat().st_size == size


@pytest.mark.gpu
def test_torch_cap_raises_instead_of_spilling():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    code = ("import torch\nfrom training.memory_guard import cap_torch\ncap_torch(1)\n"
            "torch.empty(2**29, dtype=torch.uint8, device='cuda')\nprint('half fits', flush=True)\n"
            "torch.empty(2**31, dtype=torch.uint8, device='cuda')")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 1 and "half fits" in result.stdout and "OutOfMemoryError" in result.stderr
