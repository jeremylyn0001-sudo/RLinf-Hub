"""Shadow only. Never produces an admission or a training reward."""

from attribution import responsibility


def assess(executed, reliable, before, first, second, action_id=None, writes=()):
    business = responsibility(before, first, second, action_id, writes)
    return {
        "executed": executed,
        "reliable": reliable,
        "business": business,
        "continue_script": bool(executed and reliable and business != "unknown"),
    }
