import signal
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from local_gpu import acquire_gpu, local_server


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def test_llama_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_BIN", "/bin/echo")

    def args(*extra):
        return subprocess.check_output([SCRIPTS / "llama-local", *extra], text=True, timeout=5).split()

    assert args("-m", "test") == ["-m", "test", "--port", "8091", "--sleep-idle-seconds", "600"]
    assert args("--port", "9050", "--sleep-idle-seconds", "-1") == [
        "--port",
        "9050",
        "--sleep-idle-seconds",
        "-1",
    ]


def test_exec_keeps_lock_until_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_BIN", sys.executable)
    cmd = [
        SCRIPTS / "llama-local",
        "-c",
        "print('ready', flush=True); input()",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            with pytest.raises(SystemExit, match="llama-server"):
                acquire_gpu("Moshi")
            log = tmp_path / "server.log"
            log.write_text("untouched")
            with pytest.raises(SystemExit, match="llama-server"), local_server(["/usr/bin/true"], log):
                pytest.fail("unexpected second server")
            assert log.read_text() == "untouched"
            assert child.poll() is None
        finally:
            child.kill()
            child.wait(timeout=5)
    with acquire_gpu("next"):
        pass


def test_server_cleans_up_on_term(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    with (
        pytest.raises(SystemExit) as stopped,
        local_server([sys.executable, "-c", "import signal; signal.pause()"], tmp_path / "log") as child,
    ):
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
    assert stopped.value.code == 128 + signal.SIGTERM
    assert child.poll() is not None
    assert signal.getsignal(signal.SIGTERM) == before
    with acquire_gpu("next"):
        pass


def test_launcher_failure_releases_lock(tmp_path):
    with pytest.raises(FileNotFoundError), local_server([tmp_path / "missing"], tmp_path / "log"):
        pytest.fail("unexpected launch")
    with acquire_gpu("next"):
        pass


def test_moshi_web_refuses_before_importing_weights():
    with acquire_gpu("verification"):
        result = subprocess.run(
            [sys.executable, SCRIPTS / "moshi_web.py", "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    assert result.returncode != 0
    assert "Local GPU reserved by verification" in result.stderr
