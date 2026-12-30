import hashlib
import os
import re
import subprocess
import sys

TRACE = "6551aee2b4dd7fc2da8b7234896190d52819d36c6299d96d978f199c884dd1e0"
ACCOUNT = rb"\[colab-pool\] Account: (?:mac|vm) \([\w.+@-]+, \d+\.\d+ CU, 0 active\)\n"
UPDATE = (
    rb"\n\[colab\] A new version of Colab CLI is available: [\d.]+ \(current: 0\.8\.0\)\n"
    rb"\[colab\] Run 'colab update' to update\.\n"
    rb'\[colab\] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n\n'
)
ENDPOINT = (
    rb"ColabRequestError: Failed to issue request POST \n"
    rb"https://colab\.research\.google\.com/tun/m/assign\?nbh="
    rb"[a-f0-9]{8}_(?:[a-f0-9]{4}_){3}[a-f0-9]{5}\n[a-f0-9]{7}\.{8}&variant=GPU&accelerator="
)


class NoCapacity(RuntimeError):
    pass


def refused(log, session, gpu):
    prefix = (
        ACCOUNT
        + rb"(?:"
        + UPDATE
        + rb")?\[colab\] Creating session '"
        + re.escape(session.encode())
        + rb"'\.\.\.\n"
    )
    match = re.fullmatch(
        prefix
        + rb"(.*?)"
        + ENDPOINT
        + re.escape(gpu.encode())
        + rb": Service Unavailable\n",
        log,
        re.DOTALL,
    )
    return bool(match and hashlib.sha256(match[1]).hexdigest() == TRACE)


def execute(cmd):
    env = os.environ | {
        "PYTHONUNBUFFERED": "1",
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "120",
    }
    log = bytearray()
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as child:
        for line in child.stdout:
            if log is not None:
                log.extend(line)
                if len(log) > 16384:
                    log = None
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
    if (
        child.returncode == 1
        and log
        and refused(log, cmd[cmd.index("--session") + 1], cmd[cmd.index("--gpu") + 1])
    ):
        raise NoCapacity(hashlib.sha256(log).hexdigest())
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, cmd)
