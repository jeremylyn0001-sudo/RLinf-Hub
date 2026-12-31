"""Independent replay of completed ledgers. Does not create training credentials."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from continuation import delivered, linked
from goals import PLAN
from handoff import audit, confirmed
from PIL import Image
from recipe import APPS, CODEC, validate

from android_world_adapter import local_inference
from android_world_adapter.admission import artifact_digests
from android_world_adapter.editor_audit import (
    EDITOR_PREFIX,
    EditorView,
    _image,
    _project,
    encode,
    parse_forest,
)
from android_world_adapter.local_inference import LocalBackend
from android_world_adapter.observations import observation_frames
from tests.rollout_evidence import recorded_pair


def read(p):
    return json.loads(p.read_bytes())


def video(d, events):
    f = d / "screen.mp4"
    req = [e for e in events if e["event"] == "request"]
    trees = [e for e in events if e["event"] == "tree"]
    assert all(
        hashlib.sha256((d / e["path"]).read_bytes()).hexdigest() == e["sha256"]
        for e in trees
    )
    n = matched = 0
    for pts, frame in observation_frames(f, lossless=True):
        n += 1
        for r in req:
            if int(r["selected"]["pts"] * 1e6) == pts:
                raw = d / f"{r['frame']:02}.png"
                shown = _image(d, raw.name)
                view = EditorView.read(
                    SimpleNamespace(
                        forest=parse_forest((d / r["selected"]["tree"]).read_bytes()),
                        pixels=shown,
                    )
                )
                actual = frame
                if view:
                    assert (
                        (d / (raw.stem + ".txt"))
                        .read_bytes()
                        .endswith(EDITOR_PREFIX.encode() + encode(view.payload()))
                    )
                    assert np.array_equal(_image(d, raw.stem + "-raw.png"), frame)
                    actual = _project(frame.copy(), view.editor.identity[3:])
                matched += int(np.array_equal(shown, actual))

    assert matched == len(req), d
    return {
        "episode": str(d),
        "frames": n,
        "trees": len(trees),
        "requests": len(req),
        "matched": matched,
    }


def terminal(d, g, slot, events, path):
    goal = set(PLAN[g["name"]][-1])

    def of(key):
        return [x for x in events if x["event"] == key]

    native = path.parent / ("facts-" + d.name) / "native.json"
    values = read(native) if native.exists() else []
    ver = of("verifier_read")
    checks = [x for v in ver for x in v["facts"].get("checks", [])]
    after = [read(p) for p in path.parent.glob("after-" + d.name + "-*.json")]
    protected = len(after) == 2 and all(x.get("state") == x["before"] for x in after)
    seen = []
    for e in of("tree")[-2:]:
        tree = read(d / e["path"])
        labels = set()
        for w in tree["windows"]:
            if w.get("is_active") and w.get("is_focused"):
                for n in w["tree"]["nodes"]:
                    if n.get("is_visible_to_user"):
                        labels.update([n.get("text"), n.get("content_description")])
        seen.append(goal <= labels if any(labels) else None)
    double = (
        len(values) >= 2
        and len(ver) == 2
        and len(checks) == 4
        and all(c == checks[0] for c in checks)
    )
    if double:
        ok = goal <= set(checks[0]["labels"])
        double = (
            all(v["success"] == ok for v in values)
            and all(v["outcome"] == ("completed" if ok else "miss") for v in ver)
            and seen == [ok, ok]
            and all(c["state"] == after[0]["before"] for c in checks + values)
            if protected
            else False
        )
    ids = [e["action_id"] for e in of("dispatch")]
    receipts = [e["action_id"] for e in of("receipt")]
    unique = len(ids) == len(set(ids)) and ids == receipts
    clean = bool(protected and double and unique)
    return {
        "group": g["name"],
        "slot": d.name,
        "eligible": slot["eligible"],
        "label": slot["label"],
        "native": [v["success"] for v in values],
        "votes": [v["outcome"] for v in ver],
        "terminal_trees": seen,
        "protected": protected,
        "actions": len(ids),
        "receipts": len(receipts),
        "unique": unique,
        "consistent": clean,
    }


def processor_replay(processor, d, out, inp):
    i, t = out["frame"], out["training_trace"]
    pictures = []
    content = []

    def append(n, digest, caption):
        f = d / f"{n:02}.png"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digest, "image hash"
        pictures.append(Image.open(f).convert("RGB"))
        content.extend(
            [{"type": "image", "image": "local"}, {"type": "text", "text": caption}]
        )

    history = inp["history"]
    for j, (hx, action) in enumerate(history):
        append(
            i - len(history) + j,
            hx,
            "Action taken on the preceding screen (pixels): " + json.dumps(action),
        )
    prompt = (d / f"{i:02}.txt").read_text()
    append(i, inp["image"], ("Current screen. " if history else "") + prompt)
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    x = processor(text=text, images=pictures, return_tensors="pt")
    assert x["input_ids"][0].tolist() == t["input_ids"] == t["processor_ids"], (
        "input ids"
    )
    assert (
        processor.decode(
            t["output_ids"],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        == out["text"]
    ), "output text"


def generation(root, d, req, e, seen, processor):
    if processor is not None:
        processor_replay(processor, d, e, req["inputs"])
    rid = e["request_id"]
    assert rid not in seen
    seen.add(rid)
    (directory,) = [
        p.parent for p in (root / "shared").glob("*/receipts/" + rid + ".json")
    ]
    receipt = read(directory / (rid + ".json"))
    trace = e["training_trace"]
    assert (
        trace == receipt["training_trace"]
        and receipt["inputs"] == req["inputs"]
        and receipt["text"] == e["text"]
    )
    recipe = read(directory / "recipe.json")
    worker = Path(local_inference.__file__).with_name("thinker_worker.py")
    assert (
        recipe["runtime"]["worker"] == hashlib.sha256(worker.read_bytes()).hexdigest()
    )
    frame = d / f"{e['frame']:02}.png"
    assert hashlib.sha256(frame.read_bytes()).hexdigest() == req["inputs"]["image"]
    with Image.open(frame) as image:
        schema = CODEC.schema(image.size, APPS)
    reply = dict(
        id=rid,
        text=e["text"],
        **{k: trace[k] for k in ("input_ids", "output_ids", "logprobs")},
    )
    LocalBackend(directory, recipe, schema).verify(
        reply, rid, read(directory / (rid + ".request"))["seed"], req["inputs"]
    )


def actions(d, events, results):
    job = d.parents[2].name
    reads = {e["tree"]: e for e in events if e["event"] == "handoff_read"}
    for sel in events:
        if sel["event"] != "selected" or sel["tree"] not in reads:
            continue
        pair = [reads[sel[k]] for k in ("first_tree", "tree")]
        a, b = pair
        uids = [
            confirmed(
                r["data"], r["rows"], r["src"], r["dst"], r["log"], r.get("after")
            )
            if "data" in r
            else None
            for r in pair
        ]
        assert a["key"] == b["key"]
        results["transfers"].append(
            {
                "job": job,
                "slot": d.name,
                "action": a["key"],
                "cross": a["src"] != a["dst"],
                "paired": a["dst"] == b["dst"] and uids[0] and uids[0] == uids[1],
                "uid": uids[0],
                "business": a["state"] == b["state"]
                and a["state"]["facts"] == a["prior"]["facts"]
                if a["state"] and a["prior"]
                else False,
            }
        )

    side = d.parent / "system" / d.name
    callbacks = (
        list(map(json.loads, (side / "callbacks.jsonl").read_text().splitlines()))
        if (side / "callbacks.jsonl").exists()
        else []
    )
    used = set()
    for i, e in enumerate(events):
        if e["event"] != "dispatch":
            continue
        key = e["action_id"]
        refs = [v for v in events if v.get("action_id") == key]
        commands = [v["command"] for v in refs if v["event"] == "adb"]
        rec = [v for v in refs if v["event"] == "receipt"]
        status = (
            "receipt"
            if len(rec) == 1 and len(commands) == rec[0]["calls"]
            else "unconfirmed"
        )
        results["dispatch"].append(
            {
                "task": job,
                "slot": d.name,
                "action_id": key,
                "action": e["action"],
                "adb": commands,
                "status": status,
            }
        )
        if not (side / (key + ".json")).exists() or status != "receipt":
            continue
        record = read(side / (key + ".json"))
        assert record["id"] == key
        uid = linked(record, callbacks)
        assert not uid or uid not in used
        used.add(uid)
        stop = next(
            (v["t"] for v in events[i + 1 :] if v["event"] == "dispatch"), float("inf")
        )
        post = [v for v in events if rec[0]["t"] < v["t"] < stop]
        pair = any(
            v["event"] == "shadow_pair" and recorded_pair(d, events, v, rec[0])
            for v in post
        )
        results["execution"].append(
            {
                "job": job,
                "slot": d.name,
                "action": key,
                "delivery": delivered(record),
                "execution": uid,
                "pair": pair,
                "selected": any(v["event"] == "selected" for v in post),
            }
        )


def replay(root, out, partial=False, processor=None):
    validate()
    results = defaultdict(list)
    seen = set()
    ledgers = sorted((root / "jobs").glob("*/out/g*/experiment.json"))
    if not ledgers or (not partial and {read(f)["name"] for f in ledgers} != set(PLAN)):
        raise ValueError(
            "Expected all seven completed tasks. Use --partial for interrupted archives."
        )
    assert len(ledgers) == len({read(f)["name"] for f in ledgers}), "Repeated group"
    for f in ledgers:
        g = read(f)
        assert len(g["slots"]) == 4 and g["max_steps"] == 24
        assert len(g["slots"]) + len(g["replaced"]) <= g["attempt_cap"]
        assert len(
            {slot["directory"] for slot in g["slots"] + g["replaced"]}
        ) == 4 + len(g["replaced"])
        results["groups"].append(
            {
                "task": g["name"],
                "slots": len(g["slots"]),
                "extra": len(g["replaced"]),
                "eligible": sum(x["eligible"] for x in g["slots"]),
                "rewards": [x["reward"] for x in g["slots"]],
                "status": g["group_status"],
                "trainable": g["trainable"],
                "seconds": g["seconds"],
            }
        )
        for replaced, slots in [(False, g["slots"]), (True, g["replaced"])]:
            for slot in slots:
                d = f.parent / slot["directory"]
                events = (
                    list(map(json.loads, (d / "events.jsonl").read_text().splitlines()))
                    if (d / "events.jsonl").exists()
                    else []
                )
                requests = {e["frame"]: e for e in events if e["event"] == "request"}
                for e in events:
                    if e["event"] == "reply":
                        generation(root, d, requests[e["frame"]], e, seen, processor)
                if requests or (d / "screen.mp4").exists():
                    results["video"].append(video(d, events))
                actions(d, events, results)
                evidence = terminal(d, g, slot, events, f)
                results["evidence"].append(evidence)
                if slot["eligible"]:
                    assert requests and len(requests) == sum(
                        e["event"] == "reply" for e in events
                    )
                    m = read(d / "episode.json")
                    assert (
                        slot["sealed"]
                        and not slot["audit"]
                        and not m["exclusions"]
                        and m["reward"] == slot["reward"]
                    )
                    assert m["files"] == artifact_digests(d) and evidence["consistent"]
                    assert audit(
                        events,
                        m["records"],
                        require_touch=not g.get("historical", True),
                    )
                results["episodes"].append(
                    dict(
                        task=g["name"],
                        slot=d.name,
                        replaced=replaced,
                        **{
                            k: slot[k]
                            for k in (
                                "steps",
                                "status",
                                "label",
                                "native",
                                "termination",
                                "reward",
                                "eligible",
                                "outcome",
                                "audit",
                            )
                        },
                    )
                )
    ids = [entry["action_id"] for entry in results["dispatch"]]
    assert len(ids) == len(set(ids)), "Repeated dispatch"
    out.mkdir(parents=True)
    for key, rows in results.items():
        if rows:
            with (out / (key + ".csv")).open("x") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print({k: len(v) for k, v in results.items()}, len(seen), "verified replies")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--processor", type=Path)
    args = parser.parse_args()
    processor = None
    if args.processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
    replay(args.root, args.out, args.partial, processor)
