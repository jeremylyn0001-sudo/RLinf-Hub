"""Diagnostic only. Inputs are two reads of task-protected fields and observed writes."""


def responsibility(before, first, second, action_id=None, writes=()):
    if first != second or not before or before.keys() != first.keys():
        return "unknown"
    delta = {k: v for k, v in first.items() if before[k] != v}
    if not delta:
        return "unchanged" if not writes else "unknown"
    if not action_id or len(writes) != len(delta):
        return "unknown"
    if any(w.get("origin") != action_id or w.get("ok") is not True for w in writes):
        return "unknown"
    return (
        "attributed" if {w["field"]: w["value"] for w in writes} == delta else "unknown"
    )
