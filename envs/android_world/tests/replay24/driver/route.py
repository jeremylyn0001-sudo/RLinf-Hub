import re


def focus(o):
    m = re.fullmatch(r"mCurrentFocus=Window\{(\w+) u0 ([\w.]+)/(\S+)\}", o["focus"])
    return m.groups() if m else None


def route(src, dst, uid, launch, log):
    if not src or not dst or re.search("am_anr|am_crash", log):
        return False
    changes = re.findall(r"Focus (entering|leaving) (\w+)", log)
    creates = [l for l in log.splitlines() if "wm_create_activity" in l]
    if src == dst:
        return not changes and not launch and not creates
    token, pkg, cls = dst
    if src[1] != pkg or changes != [("leaving", src[0]), ("entering", token)]:
        return False
    name = pkg + "/" + cls
    short = pkg + "/" + cls.removeprefix(pkg) if cls.startswith(pkg + ".") else name
    return (
        launch == [(uid, short)]
        and len(creates) == 1
        and ("," + short + "," in creates[0] or "," + name + "," in creates[0])
        and f"Focus entering {token} {name} (server)" in log
    )


def uninterrupted(src, dst, rows, log):
    """Same endpoints do not imply continuous focus. Replay the full interval."""
    start, end = (focus({"focus": value}) for value in (src, dst))
    launches = [
        (r["record"]["id"], r["record"]["target"])
        for r in rows
        if r["record"].get("phase") == "launch"
    ]
    return start == end and route(start, end, None, launches, log)
