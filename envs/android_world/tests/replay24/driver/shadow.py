import json
import time

from android_world_adapter.phone_tasks import _foreground
from android_world_adapter.snapshot import Branch
from handoff import Handoff
from monitor import Monitor
from optional_probe import diagnostic
from probe import adb, start
from receiver import target
from tests.rollout_evidence import FrameWitness, StateReads


class EvidenceBranch(Handoff, FrameWitness, StateReads, Branch):
    experimental_target = target

    def __init__(self, parent, directory):
        super().__init__(parent, directory)
        self.monitor = None
        self.post, self.used, self.proofs = [], set(), {}
        with diagnostic("setup"):
            self.side = directory.parent / "system" / directory.name
            self.side.mkdir(parents=True)
            start()
            self.monitor = Monitor(self.side / "callbacks.jsonl")
            self.monitor.window_probe = True
            self.resources.callback(self.finish_trace)
            adb("shell", "atrace --async_start -b 16384 input view")

    def finish_trace(self):
        with diagnostic("stop"):
            (self.side / "end.trace").write_text(self.trace("stop"))
        with diagnostic("detach"):
            self.monitor.close()

    @staticmethod
    def trace(mode):
        return adb(
            "shell",
            f"atrace --async_{mode} input view | grep -E 'deliverInputEvent|enqueueDispatchEntriesLocked|entries-in-buffer' || true",
        )

    def prepare(self, action, before):
        if self.monitor and action.type in ("click", "long_press"):
            with diagnostic("attach"):
                self.monitor.attach(_foreground(self.env))
        return super().prepare(action, before)

    def step(self, action):
        result = super().step(action)
        if self.monitor and action.action_type == "click":
            with diagnostic("record"):
                r = self.records[-1]
                if r.get("receipt"):
                    history = adb("shell", "dumpsys input").partition("RecentQueue:")[
                        2
                    ][:6000]
                    data = {
                        "split": self.split,
                        "before": self.before_wm,
                        "id": r["action_id"],
                        "owner": r.get("owner"),
                        "calls": r["calls"],
                        "history": history,
                        "trace": self.trace("dump"),
                        "origin": self.video.origin,
                        "end": time.perf_counter(),
                    }
                    with (self.side / (r["action_id"] + ".json")).open("x") as f:
                        json.dump(data, f)
        return result

    def _business_read(self, phase, **kwargs):
        tree = kwargs.get("tree")
        if phase == "after" and tree and tree == getattr(self, "_post_tree", None):
            return self.post[-1]
        value = super()._business_read(phase, **kwargs)
        if phase == "before":
            self.post = []
            self._post_tree = None
        if phase == "after":
            self._post_tree = tree
            self.post.append(value)
        return value
