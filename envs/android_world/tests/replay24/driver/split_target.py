"""Isolated replay only. A proposal is never a ClickTarget or a training permit."""

import re

from android_world_adapter.click_target import contains, index_tree
from android_world_adapter.observations import read_forest


def proposal(forest, x, y):
    windows = [w for w in forest.windows if contains(w, x, y)]
    if len(windows) != 1 or not windows[0].is_active or not windows[0].is_focused:
        return None
    index = index_tree(windows[0])
    if not index:
        return None
    nodes, parents = index
    hits = {i for i, n in nodes.items() if n.is_visible_to_user and contains(n, x, y)}
    if len(hits - {parents.get(i) for i in hits}) < 2:
        return None
    owners = [i for i in hits if nodes[i].is_clickable]
    if len(owners) != 1:
        return None
    n = nodes[owners[0]]
    b = n.bounds_in_screen
    seen = set()
    i = owners[0]
    while i is not None:
        if i in seen or i not in hits or not nodes[i].is_enabled:
            return None
        seen.add(i)
        i = parents.get(i)
    return (
        n.package_name,
        n.class_name,
        n.view_id_resource_name,
        (b.left, b.top, b.right, b.bottom),
        n.text,
        n.content_description,
    )


def live(nodes, x, y):
    hits = []
    for n in nodes:
        if n.get("clickable") != "true":
            continue
        box = tuple(map(int, re.findall(r"-?\d+", n.get("bounds"))))
        l, t, r, b = box
        if l <= x < r and t <= y < b:
            hits.append(
                n.get("enabled") == "true"
                and (
                    n.get("package"),
                    n.get("class"),
                    n.get("resource-id"),
                    box,
                    n.get("text"),
                    n.get("content-desc"),
                )
            )
    return hits[0] if len(hits) == 1 else None


def archived(src, x, y):
    import json

    with (src / "events.jsonl").open() as f:
        events = list(map(json.loads, f))
    (req,) = [e for e in events if e["event"] == "request"]
    trees = [req["selected"]["tree"]] + [
        e["path"]
        for e in events
        if e["event"] == "tree" and e["phase"] == "pre_dispatch"
    ]
    if len(trees) < 2:
        return None
    candidates = {proposal(read_forest(src / t), x, y) for t in trees}
    return candidates.pop() if len(candidates) == 1 else None
