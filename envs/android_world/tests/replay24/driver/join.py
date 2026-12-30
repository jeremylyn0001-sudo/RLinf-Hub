"""Offline attribution experiment only. Never writes to an episode."""

import json
import re


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return list(map(json.loads, p.open()))


def trace_ok(index, history, pkg, pid, x, y, ms, ids):
    q, r, c = index
    ns = str(ms * 1000000)
    matches = re.findall(
        r"MotionEvent\(deviceId=-1, eventTime=(\d+), source=TOUCHSCREEN, displayId=0, action=(\w+), .*?pointers=\[0: \(([\d.]+), ([\d.]+)\)",
        history,
    )
    if [k for t, k, a, b in matches if t == ns and (float(a), float(b)) == (x, y)] != [
        "DOWN",
        "UP",
    ]:
        return False
    found = [
        i
        for i, v in r.items()
        if v == [(str(pid), ns)]
        and len(q[i]) == 1
        and q[i][0][1] == pkg
        and c[str(pid), i] == 1
    ]
    return (
        len(found) == 2
        and found[-1] == ids[-1]
        and (len(ids) == 1 or ids == found)
        and q[found[0]] == q[found[1]]
    )
