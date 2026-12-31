"""Recheck archived single-tap inputs and callback swaps without an emulator."""

import csv
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from continuation import delivered, linked
from split import assess


def read(path):
    return json.loads(path.read_bytes())


def evidence(d):
    step = d / "0"
    x, y, start, _ = read(step / "input")
    stop = read(step / "result.json")["stop"]
    pkg = read(d / "owner.json")[3]
    targets = []
    for n in ElementTree.parse(d / "initial.xml").iter("node"):
        l, t, r, b = map(int, re.findall(r"-?\d+", n.get("bounds")))
        if (
            n.get("package") == pkg
            and n.get("enabled") == n.get("clickable") == "true"
            and l <= x < r
            and t <= y < b
        ):
            targets.append(
                {"package": pkg, "role": n.get("class"), "bounds": [l, t, r, b]}
            )
    owner = targets[0] if len(targets) == 1 else {"package": pkg}
    record = {
        "owner": owner,
        "split": True,
        "origin": 0,
        "end": stop,
        "trace": (step / "trace").read_text(),
        "history": (step / "history").read_text(),
        "touch": [
            (d / "first.windows").read_text(),
            (d / "last.windows").read_text(),
            pkg,
        ],
        "calls": [{"actuation": True, "command": "tap", "x": x, "y": y, "sent": start}],
    }
    rows = [
        e
        for e in map(json.loads, (d / "events").read_text().splitlines())
        if start <= e["t"] <= stop
    ]
    return record, rows


def replay(root):
    trials = {path.parent: evidence(path.parent) for path in root.glob("*/owner.json")}
    reference = {
        r["trial"]: r
        for r in csv.DictReader((root / "audit.csv").read_text().splitlines())
    }
    assert trials and {d.name for d in trials} == set(reference)
    history = callbacks = received = executed = 0
    for d, (record, rows) in trials.items():
        step = d / "0"
        ref = reference[d.name]
        uid = delivered(record)
        assert uid and uid == ref["delivery"]
        received += 1
        click = None
        if "bounds" in record["owner"]:
            click = linked(record, rows)
            assert not linked(record, rows + rows)
        assert (click or "") == ref["callback"]
        executed += bool(click)
        verdict = assess(
            bool(click),
            read(step / "view/valid"),
            read(d / "initial.json")["state"],
            read(step / "a.json")["state"],
            read(step / "b.json")["state"],
        )
        assert verdict["business"] == ref["business"]
        for other, (alt, events) in trials.items():
            if other == d:
                continue
            assert not delivered({**record, "history": alt["history"]})
            history += 1
            if "bounds" in record["owner"]:
                # Test the callback independently of the host's capture interval.
                assert not linked(
                    {
                        **record,
                        "origin": -record["calls"][0]["sent"],
                        "end": float("inf"),
                    },
                    events,
                )
                callbacks += 1
    print(
        received,
        "deliveries",
        executed,
        "callbacks",
        history,
        "history swaps",
        callbacks,
        "callback swaps",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    replay(Path(sys.argv[1]))
