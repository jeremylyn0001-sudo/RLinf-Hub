# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from tests.callback_evidence import callback_id, delivery, window


def test_window_delivery_does_not_imply_execution(monkeypatch):
    row = (
        "name='abc Overlay', displayId=0, inputConfig=NOT_FOCUSABLE, "
        "touchableRegion=[0,5][20,15], ownerPid=42, ownerUid=100"
    )
    owner = window(row.replace("NOT_FOCUSABLE", "SPY") + "\n" + row, 1, 5)
    assert owner == ("abc Overlay", 42, 100)
    assert window(row, 1, 15) is None
    trace = "".join(
        f"enqueueDispatchEntriesLocked(inputChannel=abc Overlay (server), id={hex(i)})\n"
        f"B|42|deliverInputEvent src=0x1002 eventTimeNano=1000000 id={hex(i)}\n"
        f"F|42|deliverInputEvent|{i}\n"
        for i in (1, 2)
    )
    history = "".join(
        f"MotionEvent(deviceId=-1, eventTime=1000000, source=TOUCHSCREEN, displayId=0, action={kind}, pointers=[0: (1, 5)])\n"
        for kind in ("DOWN", "UP")
    )
    target = (*owner, "pkg")
    index, up = delivery(trace, history, target, 1, 5)
    assert up == "0x2"
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parent / "replay24/driver"))
    from continuation import linked
    from handoff import audit

    calls = [{"command": "tap", "x": 1, "y": 5, "sent": 0, "actuation": True}]
    data = {
        "id": "a",
        "owner": {"package": "pkg"},
        "calls": calls,
        "touch": [row, row, "pkg"],
        "trace": trace,
        "history": history,
        "origin": 0,
        "end": 1,
    }
    assert linked(data, []) is None
    src = "mCurrentFocus=Window{abc u0 pkg/.Activity}"
    events = [
        {
            "event": "handoff_read",
            "tree": t,
            "key": "a",
            "src": src,
            "dst": src,
            "data": data,
            "rows": [],
            "log": "",
            "writes": [],
        }
        for t in (1, 2)
    ]
    records = [
        {
            "action_id": "a",
            "calls": calls,
            "post": {"first_tree": 1, "tree": 2},
            "owner": data["owner"],
            "receipt": True,
        }
    ]
    assert audit(events, records, require_touch=True)
    events[1]["writes"] = [{"phase": "applyBatch"}]
    assert not audit(events, records, require_touch=True)
    events[1]["writes"] = []
    data["touch"][1] = row.replace("42", "43")
    assert not audit(events, records, require_touch=True)
    assert (
        callback_id(
            index, history, {"package": "pkg"}, {"command": "tap", "x": 1, "y": 5}, []
        )
        is None
    )
    assert delivery(trace, history, target, 2, 5) is None
    assert (
        delivery(trace.replace("abc Overlay", "abc Other"), history, target, 1, 5)
        is None
    )
    assert delivery(trace.replace("42", "43"), history, target, 1, 5) is None
    assert delivery(trace + trace, history, target, 1, 5) is None


def test_receiver_does_not_turn_delivery_into_a_click(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parent / "replay24/driver"))
    from attribution import responsibility
    from continuation import delivered, linked

    row = "name='abc Overlay', displayId=0, inputConfig=NOT_FOCUSABLE, touchableRegion=[0,5][20,15], ownerPid=42, ownerUid=100"
    rec = {
        "touch": [row, row, "pkg"],
        "owner": {"package": "pkg"},
        "origin": 0,
        "end": 2,
        "calls": [{"actuation": True, "command": "tap", "x": 1, "y": 5, "sent": 1}],
        "trace": "",
        "history": "",
    }
    assert delivered(rec) is None and linked(rec, []) is None
    state = {"value": 1}
    assert (
        responsibility(state, state, state, "id", [{"phase": "update", "caller": 42}])
        == "unknown"
    )
    assert responsibility(state, {"value": 2}, {"value": 2}, "id", []) == "unknown"


def test_experiment_budget_reserves_every_slot(monkeypatch):
    from types import SimpleNamespace

    from android_world_adapter import groups

    monkeypatch.setattr(groups, "replaceable", lambda ep: True)
    monkeypatch.setattr(
        groups,
        "sample_trajectory",
        lambda *args, **kwargs: SimpleNamespace(status="failed", steps=(), reward=None),
    )
    retries = []
    result = groups.sample_group(
        object,
        None,
        group_size=4,
        max_steps=24,
        experiment_cap=5,
        continue_after_failure=True,
        replacement=retries.append,
    )
    assert len(result.episodes) == 4 and retries == [1]
