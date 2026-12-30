import json
import subprocess
import sys
import threading
import time
from pathlib import Path

here = Path(__file__).parent
sys.path.append(str(here / "v/lib/python3.11/site-packages"))
import frida


class Monitor:
    def __init__(self, path):
        self.path = path
        self.device = frida.get_device_manager().add_remote_device(
            "127.0.0.1:" + (Path("/lab/port")).read_text().strip()
        )
        self.sessions = {}

    def attach(self, pkg):
        pid = int(
            subprocess.check_output(
                ["adb", "-s", "emulator-5556", "shell", "pidof", pkg],
                text=True,
                timeout=2,
            )
        )
        if pid in self.sessions:
            return
        ready = threading.Event()

        def message(msg, data):
            row = msg.get("payload", msg)
            with self.path.open("a") as f:
                print(
                    json.dumps(
                        {
                            "t": time.perf_counter(),
                            "pid": pid,
                            "package": pkg,
                            "record": row,
                        }
                    ),
                    file=f,
                )
            if row.get("phase") == "ready" or "type" in row:
                ready.set()

        session = self.device.attach(pid)
        source = (here / "view.js").read_text()
        if getattr(self, "window_probe", False):
            source = source.replace(
                "    const A=Java.use",
                (here / "window_probe.js").read_text() + "    const A=Java.use",
            )
            source = source.replace(
                "msg:++seq",
                "msg:++seq,parent:origin.msg||null,click:active && active.id",
            )
            source = source.replace(
                "const result = this.performClick();",
                "if(sameView)send({phase:'clickBegin',id:active.id,tid:Process.getCurrentThreadId()}); const result = this.performClick();",
            )
        script = session.create_script(source)
        script.on("message", message)
        self.sessions[pid] = (session, script)
        script.load()
        if not ready.wait(15):
            print("no probe ready", pid)

    def close(self):
        for session, _ in self.sessions.values():
            if not session.is_detached:
                session.detach()
