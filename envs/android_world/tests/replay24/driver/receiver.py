"""Single-shot experimental dispatch. This path is always excluded from training."""

from split_target import proposal

from android_world_adapter.click_target import (
    ClickTarget,
    contains,
    index_tree,
    resolve_click,
)


def candidate(forest, x, y):
    item = proposal(forest, x, y)
    if not item:
        return None
    (window,) = [w for w in forest.windows if contains(w, x, y)]
    nodes, parents = index_tree(window)
    (key,) = [
        i
        for i, n in nodes.items()
        if n.is_visible_to_user and n.is_clickable and contains(n, x, y)
    ]
    path = [key]
    while path[-1] in parents:
        path.append(parents[path[-1]])
    return ClickTarget(
        window.id,
        tuple(path),
        0,
        item[3],
        (window.SerializeToString(deterministic=True),),
    )


def target(session, forest, action):
    normal = resolve_click(forest, action.x, action.y)
    if normal or action.type != "click":
        return normal
    result = candidate(forest, action.x, action.y)
    if result:
        session.exclusions.add("experimental_receiver")
    return result
