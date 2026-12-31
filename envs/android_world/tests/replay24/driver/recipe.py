"""Shared inputs for rollout, constrained warmup and independent replay."""

import csv
import json
from pathlib import Path

from goals import GOALS

from android_world_adapter import collect

APPS = ("markor", "contacts", "settings", "files")
CODEC = collect.collection_codec(experimental_actions=True, structured_editor=True)
ROWS = list(
    csv.DictReader(Path(__file__).with_name("plan.csv").read_text().splitlines())
)


def validate():
    if len(ROWS) != 7 or {r["name"] for r in ROWS} != set(GOALS):
        raise ValueError("Unexpected cohort")
    for row in ROWS:
        size, steps, retries, cap = map(
            int, (row["size"], row["max_steps"], row["retry_cap"], row["attempt_cap"])
        )
        if (
            row["goal"] != GOALS[row["name"]]
            or size != 4
            or steps != collect.MAX_DECISIONS
            or steps != 24
            or retries not in (0, 1)
            or not size <= cap <= size * (1 + retries)
            or int(row["seed"]) != 9127
        ):
            raise ValueError(row["name"])


if __name__ == "__main__":
    validate()
    size = (1080, 2400)
    print(json.dumps({"size": size, "schema": CODEC.schema(size, APPS)}))
