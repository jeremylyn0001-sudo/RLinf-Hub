"""Offline shadow only. Require independent window ownership AND click provenance."""

import re


def owners(text):
    result = {}
    for block in re.split(r"(?m)^  Window #\d+ ", text)[1:]:
        header = re.match(r"Window\{(\w+) u0 (\S+)\}:", block)
        session = re.search(
            r"mDisplayId=(\d+) .*?mSession=Session\{(\w+) (\d+):", block
        )
        app = re.search(r"mOwnerUid=(\d+) .*?package=(\S+)", block)
        token = re.search(r"mActivityRecord=ActivityRecord\{(\w+) u0 (\S+)\}", block)
        if header and session and app and token:
            key, name = header.groups()
            if key in result:
                raise ValueError("Duplicate window")
            result[key] = (name, *session.groups(), *app.groups(), *token.groups())
    return result


def owned(src, dst, before, after):
    if not src or not dst or src[1:] != dst[1:] or dst[0] in before:
        return False
    owner = before.get(src[0])
    if not owner or owner != after.get(src[0]) or owner != after.get(dst[0]):
        return False
    return (
        owner[0] == owner[-1] == "/".join(src[1:])
        and owner[5] == src[1]
        and [k for k, v in after.items() if v == owner and k not in before] == [dst[0]]
    )


def linked_window(src, dst, owner, uid, rows, log):
    """Match the exact queued Message inside performClick to the new client channel."""
    if not uid or re.search("wm_create_activity|am_anr|am_crash", log):
        return False
    if re.findall(r"Focus (entering|leaving) (\w+)", log) != [
        ("leaving", src[0]),
        ("entering", dst[0]),
    ]:
        return False
    channel = dst[0] + " " + "/".join(dst[1:])
    if "Focus entering " + channel + " (server)" not in log:
        return False
    if {(str(e["pid"]), e["package"]) for e in rows} != {(owner[3], owner[5])}:
        return False
    ev = [e["record"] for e in rows]

    def one(phase, msg=None):
        (i,) = [
            i
            for i, e in enumerate(ev)
            if e.get("phase") == phase and (msg is None or e.get("msg") == msg)
        ]
        return i

    try:
        w = one("window")
        window = ev[w]
        tag = window["tag"]
        if (
            window["channel"] != channel + " (client)"
            or tag["click"] != uid
            or tag["id"] != uid
        ):
            return False
        start, stop = one("clickBegin"), one("performClick")
        q, b, e = [one(k, tag["msg"]) for k in ("enqueue", "begin", "end")]
        p = tag["parent"]
        if not p or not (
            one("begin", p) < start < q < stop < one("end", p) < b < w < e
        ):
            return False
        return (
            not any(
                x.get("phase") in ("window_error", "launch") or "error" in x for x in ev
            )
            and ev[start]["id"] == ev[stop]["ctx"]["id"] == uid
            and ev[start]["tid"] == window["tid"] == tag["tid"]
            and ev[q]["ok"]
            and all(tag.items() <= ev[i].items() for i in (q, b, e))
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
