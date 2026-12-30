"""Excluded experimental continuations. The production video selector owns both reads."""

import json

from android_world_adapter.admission import digest, encode
from attribution import responsibility
from join import trace_ok
from optional_probe import diagnostic
from tests.callback_evidence import callback_id, navigation_message, trace_index


def linked(record, rows):
    calls = [c for c in record["calls"] if c["actuation"]]
    if len(calls) != 1 or not record["owner"] or calls[0]["command"] != "tap":
        return None
    call = calls[0]
    since = record["origin"] + call["sent"]
    rows = [x for x in rows if since <= x["t"] <= record["end"]]
    index = trace_index(record["trace"])
    match = callback_id(index, record["history"], record["owner"], call, rows)
    if match or record.get("split"):
        return match
    events = [x["record"] for x in rows]
    inputs = [x for x in events if x.get("phase") == "input"]
    ups = [x for x in events if x.get("phase") == "up"]
    if len(ups) != 1 or [x["action"] for x in inputs] != [0, 1]:
        return None
    (up,) = ups
    ids = [x["id"] for x in inputs]
    if len({(x["pid"], x["package"]) for x in rows}) != 1:
        return None
    pkg = record["owner"]["package"]
    if (
        rows[0]["package"] == pkg
        and up["id"] == ids[-1]
        and (up["x"], up["y"]) == (call["x"], call["y"])
        and trace_ok(
            index,
            record["history"],
            pkg,
            rows[0]["pid"],
            call["x"],
            call["y"],
            up["ms"],
            ids,
        )
        and navigation_message(events, up["id"])
    ):
        return up["id"]


def proof(s):
    # windowed_effect already checks matching activity and both post reads.
    with diagnostic("execution"):
        record = s.records[-1]
        key = record["action_id"]
        if not record.get("receipt") or not s._prior or not s.post:
            return None
        first, last = s.post[0], s.post[-1]
        if (
            not first
            or not last
            or responsibility(s._prior["facts"], first["facts"], last["facts"])
            != "unchanged"
        ):
            return None
        if key not in s.proofs:
            s.proofs[key] = None
            data = json.loads((s.side / (key + ".json")).read_text())
            rows = list(
                map(json.loads, (s.side / "callbacks.jsonl").read_text().splitlines())
            )
            ident = linked(data, rows)
            if not ident or data["id"] != key or ident in s.used:
                return None
            s.used.add(ident)
            s.proofs[key] = digest(encode([key, ident, data, rows]))
            s.log(
                "callback_witness",
                observation_id=key,
                input_id=ident,
                proof=s.proofs[key],
            )
        return s.proofs[key]
