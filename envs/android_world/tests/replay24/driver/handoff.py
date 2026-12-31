"""Replay the input join separately from the visual effect and terminal label."""

import json

from attribution import responsibility
from continuation import delivered, linked
from route import focus, route, uninterrupted
from window_owner import linked_window, owned, owners

from android_world_adapter.admission import Effect, digest, encode
from android_world_adapter.click_target import resolve_click
from tests.callback_evidence import trace_index


def current():
    from probe import adb

    return adb("shell", "dumpsys window | grep mCurrentFocus")


def confirmed(data, rows, source, dest, log, after=None):
    src, dst = [focus({"focus": x}) for x in (source, dest)]
    uid = linked(data, rows)
    if not uid or not src or not dst:
        return None
    queued = trace_index(data["trace"])[0]
    events = [x["record"] for x in rows]
    ids = [x["id"] for x in events if x.get("phase") == "input"]
    launch = [(x["id"], x["target"]) for x in events if x.get("phase") == "launch"]
    if len(ids) != 2 or uid != ids[-1] or any(queued.get(i) != [src[:2]] for i in ids):
        return None
    if route(src, dst, uid, launch, log):
        return uid
    if after and src != dst and src[1:] == dst[1:]:
        before = owners(data["before"])
        if owned(src, dst, before, owners(after)) and linked_window(
            src, dst, before[src[0]], uid, rows, log
        ):
            return uid


def continuous(packet):
    return uninterrupted(packet["src"], packet["dst"], packet["rows"], packet["log"])


def audit(events, records, *, require_touch=False):
    try:
        used = set()
        deliveries = set()
        reads = {e["tree"]: e for e in events if e["event"] == "handoff_read"}
        for rec in records:
            if not rec.get("post") or not any(
                c["command"] == "tap" for c in rec.get("calls", [])
            ):
                continue
            post = rec["post"]
            a, b = [reads[post[k]] for k in ("first_tree", "tree")]
            key = rec["action_id"]
            if (
                a["key"] != key
                or b["key"] != key
                or not a["src"]
                or a["src"] != b["src"]
                or a["dst"] != b["dst"]
            ):
                return False
            if require_touch:
                ids = set()
                for entry in (a, b):
                    evidence = entry["data"]
                    if (
                        evidence["id"] != key
                        or evidence["calls"] != rec["calls"]
                        or evidence["owner"] != rec["owner"]
                        or entry["writes"]
                        or not rec.get("receipt")
                    ):
                        return False
                    ids.add(delivered(evidence))
                if len(ids) != 1 or None in ids or ids & deliveries:
                    return False
                deliveries.update(ids)
            shifts = [
                e for e in events if e["event"] == "shift_pair" and e["key"] == key
            ]
            shifted = any(e["tree"] == a["tree"] for e in shifts)
            if len(shifts) > 1:
                return False
            if a["src"] == a["dst"] and not shifted:
                if not all(map(continuous, (a, b))):
                    return False
                if not a["data"].get("split"):
                    continue
            if shifted:
                first = reads[shifts[0]["previous"]]
                if (
                    first["key"] != key
                    or first["dst"] != a["dst"]
                    or first["state"] != a["state"]
                ):
                    return False
            data = a["data"]
            if (
                data["id"] != key
                or data["calls"] != rec["calls"]
                or data["owner"] != rec["owner"]
                or not rec.get("receipt")
                or not a["state"]
                or a["state"] != b["state"]
                or a["prior"] != b["prior"]
                or a["prior"]["facts"] != a["state"]["facts"]
            ):
                return False
            uid = confirmed(
                data, a["rows"], a["src"], a["dst"], a["log"], a.get("after")
            )
            if (
                not uid
                or uid in used
                or confirmed(
                    b["data"], b["rows"], b["src"], b["dst"], b["log"], b.get("after")
                )
                != uid
            ):
                return False
            used.add(uid)
        return True
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False


class Handoff:
    def audit_handoffs(self, events, records):
        return audit(events, records, require_touch=self.system_touch)

    def unchanged(self):
        return bool(
            self._prior
            and self.post
            and self.post[0]
            and self.post[-1]
            and responsibility(
                self._prior["facts"],
                self.post[0]["facts"],
                self.post[-1]["facts"],
                self.records[-1]["action_id"],
                self.writes,
            )
            == "unchanged"
        )

    @staticmethod
    def read_surface():
        from probe import adb

        return adb(
            "shell",
            "dumpsys activity top | grep -E 'mAppBounds=|InsetsSource type=ITYPE_(STATUS|NAVIGATION)_BAR'",
        )

    def prepare(self, action, before):
        from probe import adb

        if action.type == "click":
            self.writes = []
            self.split = resolve_click(before.forest, action.x, action.y) is None
            self.before_wm = adb("shell", "dumpsys window windows")
            self.source = current()
            adb("shell", "logcat -b events -c")
            self.reads = {}
        return super().prepare(action, before)

    def read_join(self, tree):
        from probe import adb

        if tree in self.reads:
            return self.reads[tree]
        key = self.records[-1]["action_id"]
        state = self._business_read("after", tree=tree)
        dest = current()
        packet = {
            "key": key,
            "tree": tree,
            "src": self.source,
            "dst": dest,
            "prior": self._prior,
            "state": state,
        }
        uid = None
        path = self.side / (key + ".json")
        history = self.side / "callbacks.jsonl"
        if path.exists() and history.exists():
            data = json.loads(path.read_bytes())
            (tap,) = [c for c in data["calls"] if c["actuation"]]
            start = data["origin"] + tap["sent"]
            with history.open() as stream:
                observed = [x for x in map(json.loads, stream) if start <= x["t"]]
            rows = [x for x in observed if x["t"] <= data["end"]]
            if self.system_touch:
                # Binder PID and timing do not prove which action caused a write.
                self.writes = [
                    x["record"]
                    for x in observed
                    if x["record"].get("phase") in ("update", "applyBatch")
                ]
                packet["writes"] = self.writes
                if self.writes:
                    self.exclusions.add("unattributed_write")
                if not delivered(data):
                    self.exclusions.add("missing_touch_window")
            log = adb(
                "shell",
                "logcat -b events -d -v monotonic -s input_focus wm_create_activity am_anr am_crash",
            )
            packet.update(data=data, rows=rows, log=log)
            if dest != self.source:
                packet["after"] = adb("shell", "dumpsys window windows")
            if (
                state
                and self._prior
                and self._prior["facts"] == state["facts"]
                and not self.writes
            ):
                uid = confirmed(data, rows, self.source, dest, log, packet.get("after"))
        self.log("handoff_read", **packet)
        self.reads[tree] = uid, dest, state, "log" in packet and continuous(packet)
        return self.reads[tree]

    def allow_shift(self, previous, tree):
        if previous not in getattr(self, "reads", {}):
            return False
        first = self.reads[previous]
        if first[0] and first == self.read_join(tree):
            self.log(
                "shift_pair",
                key=self.records[-1]["action_id"],
                previous=previous,
                tree=tree,
            )
            return True
        return False


def observe(probe):
    def read(s, action, before, state):
        if action.type != "click":
            return probe(s, action, before, state)
        uid, dst, facts, stable = s.read_join(s.last_tree)
        effect = probe(s, action, before, state)
        if dst == s.source:
            return effect if stable and (not s.split or uid) else None
        if not uid:
            return None
        if focus({"focus": dst})[1:] == focus({"focus": s.source})[1:]:
            s.exclusions.add("experimental_window")
        if effect is not None:
            return effect
        # The callback-only path remains excluded exactly as for a same-window tap.
        s.exclusions.add("callback_replay")
        return Effect(
            "changed", digest(encode([s.records[-1]["action_id"], uid, dst, facts]))
        )

    return read
