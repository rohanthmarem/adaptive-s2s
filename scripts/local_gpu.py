import fcntl
import os
import signal
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import current_thread, main_thread


def acquire_gpu(name):
    directory = Path.home() / ".cache" / "adaptive-s2s"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (directory / "local-llm-gpu.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        owner = lock.read().strip() or "another local model"
        lock.close()
        raise SystemExit(
            f"Local GPU reserved by {owner}. Stop that launcher before starting {name}."
        ) from None
    lock.seek(0)
    lock.truncate()
    lock.write(f"{name} (launcher PID {os.getpid()})\n")
    lock.flush()
    return lock


@contextmanager
def local_server(command, log_path):
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    with acquire_gpu("llama-server verification") as lock, log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        previous = signal.getsignal(signal.SIGTERM)
        handle_term = current_thread() is main_thread() and previous == signal.SIG_DFL
        try:
            if handle_term:
                signal.signal(signal.SIGTERM, stop)
            yield proc
        finally:
            if handle_term:
                signal.signal(signal.SIGTERM, previous)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def exec_model(name, command):
    with acquire_gpu(name) as lock:
        os.set_inheritable(lock.fileno(), True)
        os.execvp(command[0], command)
