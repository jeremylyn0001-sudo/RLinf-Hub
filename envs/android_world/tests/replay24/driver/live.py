"""Evaluation only. Real local inference under the unmodified PR's session lifecycle."""

import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

from goals import BLOCKED, GOALS, facts
from recipe import APPS, CODEC, ROWS, validate
from shadow import EvidenceBranch

from android_world_adapter import collect
from android_world_adapter.device_evidence import reset_witness
from android_world_adapter.grading import Finding
from android_world_adapter.groups import sample_group
from android_world_adapter.local_inference import LocalBackend
from android_world_adapter.phone_tasks import _foreground, _resumed_package
from android_world_adapter.snapshot import Snapshot
from android_world_adapter.trajectory import ObservationPolicy
from tests.rollout_evidence import windowed_effect

validate()
if not __debug__:
    raise RuntimeError("Experiment requires assertions")
if sys.argv[1:] == ["--check"]:
    from inspect import signature

    from android_world_adapter.touch import owner_at

    if (
        "resolver" not in signature(owner_at).parameters
        or "experiment_cap" not in signature(sample_group).parameters
    ):
        raise RuntimeError("Stage the matching adapter and experiment patch first")
    print("Loaded evidence branch and", len(ROWS), "task definitions")
    raise SystemExit
if (
    len(sys.argv) not in (2, 3)
    or sys.argv[1] not in GOALS
    or (len(sys.argv) == 3 and sys.argv[2] != "--historical")
):
    raise ValueError("Expected a plan name and optional --historical")
root = Path("/lab/out")
root.mkdir()
name = sys.argv[1]
directory = root / "baseline"
directory.mkdir()


def save(file, data):
    p = directory / file
    p.with_suffix(".tmp").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    p.with_suffix(".tmp").rename(p)


class MobileGoal:
    start_on_home_screen = True

    def __init__(self):
        self.params = {"name": name}
        self.goal = GOALS[name]
        self.reads = []

    def initialize_task(self, env):
        from goals import facts, setup

        setup(name, env)
        self.before = facts(name, env)
        save("before.json", self.before)

    def read_business_state(self, env):
        return facts(name, env)

    def is_successful(self, env):
        from goals import facts, primary

        state = facts(name, env)
        answer = getattr(env, "interaction_cache", None)
        success = primary(name, env)
        self.reads.append({"state": state, "answer": answer, "success": success})
        save("native.json", self.reads)
        return float(success)

    def tear_down(self, env):
        from goals import facts

        for i in range(2):
            start = time.perf_counter()
            a = facts(name, env)
            save(
                f"after-{i}.json",
                {
                    "begin": start,
                    "end": time.perf_counter(),
                    "state": a,
                    "answer": getattr(env, "interaction_cache", None),
                },
            )
            time.sleep(0.25)


def witness(s):
    from goals import facts

    a = facts(name, s.env)
    if a != s.task.before:
        raise ValueError("initial state changed")
    return {**reset_witness(s), "business": a}


def verify(s, transitions):
    from goals import facts, judge

    a = facts(name, s.env)
    evidence = {"before": s.task.before, "after": a}
    v = judge(name, s.env, s.task.before, evidence)
    if _foreground(s.env) != _resumed_package(s.env):
        v = "unknown"
    return Finding(v, s.task.goal, evidence)


exp = True
from continuation import proof
from handoff import observe

effect = windowed_effect(collect._experimental_probe, replay_click=proof)
historical = "--historical" in sys.argv[2:]
policy = ObservationPolicy(
    effect=observe(effect),
    max_replans=0 if historical else ObservationPolicy().max_replans,
)
codec = CODEC
params = {
    "observation": "application-v1",
    "handoff": True,
    "shift_budget": 1,
    "max_replans": policy.max_replans,
    "historical": historical,
    "providers": [] if historical else os.environ.get("REPLAY_PROVIDERS", "").split(),
    "structured_editor": codec.structured_editor,
    "goal": MobileGoal().goal,
    "name": name,
    "head": os.environ["REPLAY_REVISION"],
    "experimental_actions": exp,
    "max_steps": collect.MAX_DECISIONS,
    "seed": 9127,
    "snapshot": True,
    "retry_environment": True,
    "regional_recheck": True,
}
(root / "plan.json").write_text(json.dumps(params, ensure_ascii=False, indent=2))


def after_read(s, i):
    # Read only once recording, evaluation, and the adapter close have finished.
    for j in range(2):
        result = {"before": s.task.before, "begin": time.perf_counter()}
        try:
            result.update(
                state=facts(name, s.env),
                answer=getattr(s.env, "interaction_cache", None),
            )
        except Exception as exc:  # noqa: BLE001 - preserve post-close read errors
            result["error"] = str(exc)
        result["end"] = time.perf_counter()
        (root / f"after-{i}-{j}.json").write_text(
            json.dumps(result, ensure_ascii=False)
        )
        time.sleep(0.25)


def run():
    global root
    start = time.monotonic()
    print("START", name, time.ctime())
    apk = Path("/aw/forwarder.apk").read_bytes()
    assert (
        hashlib.sha256(apk).hexdigest()
        == "97a56a544e44d79f9b3181fc7dbdd72cffa908efd3d53c82afad1773061a350a"
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch(
            "android_env.wrappers.a11y_grpc_wrapper._get_accessibility_forwarder_apk",
            return_value=apk,
        ),
    ):
        parent = Snapshot(
            Path(tmp),
            root / "parent",
            policy,
            source=Path("/source/AndroidWorldAvd.avd"),
            task_factory=MobileGoal,
            probe=witness,
            seed=9127,
            console_port=5556,
            grpc_port=8556,
        )
        print("PARENT READY", time.ctime(), parent.identity)
        receipts = Path("/shared/receipts")
        while not (receipts / "recipe.json").is_file():
            if time.monotonic() - start > 330:
                raise TimeoutError("Worker startup")
            time.sleep(0.5)
        backend = LocalBackend(
            receipts, json.loads((receipts / "recipe.json").read_bytes())
        )
        base = root

        for row in ROWS:
            if row["name"] != name:
                continue
            size = int(row["size"])
            cap = int(row["attempt_cap"])
            root = base / f"g{size}-{row['group']}"
            root.mkdir()
            start = time.monotonic()
            retries = int(row["retry_cap"])
            ids = iter(range(1, size + 1))

            def make(position=None, *, ids=ids, root=root):
                global directory
                i = next(ids) if position is None else f"{position}-retry"
                directory = root / f"facts-{i}"
                directory.mkdir()
                print("SLOT", i, time.ctime(), flush=True)
                b = EvidenceBranch(parent, root / str(i))
                b.system_touch = not historical
                b.providers = params["providers"]
                b.video.lossless = True
                b.experimental_recheck = True
                b.resources.callback(after_read, b, i)
                return b

            gr = sample_group(
                make,
                backend,
                group_size=size,
                scenario="unavailable" if name in BLOCKED else "available",
                max_steps=collect.MAX_DECISIONS,
                experiment_cap=cap,
                continue_after_failure=True,
                replacement=make if retries else None,
                codec=codec,
                constrained=True,
                policy=policy,
                verify=verify,
                allowed_apps=APPS,
            )
            originals = dict(gr.replaced)

            def entry(i, t, retry=False):
                d = collect._entry(i, t, retry)
                d.update(
                    termination=t.termination,
                    native=t.native_score,
                    outcome=t.outcome,
                    sealed=bool(t.admission),
                    audit=t.admission.reasons if t.admission else [],
                    steps=len(t.steps),
                )
                return d

            entries = [
                entry(i, t, i in originals) for i, t in enumerate(gr.episodes, 1)
            ]
            collect._write_ledger(
                root,
                **params,
                requested=size,
                attempt_cap=cap,
                retry_cap=retries,
                remaining=cap - len(gr.episodes) - len(originals),
                parent=parent.identity,
                seconds=time.monotonic() - start,
                group_status=gr.status,
                exclusions=gr.exclusions,
                trainable=gr.trainable,
                slots=entries,
                replaced=[entry(i, t) for i, t in gr.replaced],
            )
            print(
                "DONE",
                name,
                gr.trainable,
                [
                    (e["status"], e["label"], e["reward"], e["eligible"])
                    for e in entries
                ],
                time.ctime(),
                flush=True,
            )


try:
    run()
except Exception:
    (root / "error.log").write_text(traceback.format_exc())
    raise
