import subprocess as sp
import time
from pathlib import Path


def adb(*args):
    return sp.check_output(
        ["adb", "-s", "emulator-5556", *args], timeout=25, text=True
    ).strip()


def start():
    if adb("shell", "id -u") != "0":
        adb("root")
        adb("wait-for-device")
    assert adb("shell", "id -u") == "0"
    adb("push", "/driver/server", "/data/local/tmp/aw-trace")
    adb("shell", "chmod 700 /data/local/tmp/aw-trace")
    process = sp.Popen(
        [
            "adb",
            "-s",
            "emulator-5556",
            "shell",
            "exec /data/local/tmp/aw-trace -l 127.0.0.1:27783",
        ],
        stdin=sp.DEVNULL,
    )
    Path("/lab/port").write_text(adb("forward", "tcp:0", "tcp:27783"))
    for _ in range(35):
        if process.poll() is not None:
            raise RuntimeError("probe stopped")
        if "6C87" in adb("shell", "cat /proc/net/tcp /proc/net/tcp6").upper():
            time.sleep(0.8)
            return
        time.sleep(0.3)
    raise RuntimeError("server unavailable")
