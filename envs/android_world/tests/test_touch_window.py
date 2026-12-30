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


def test_window_delivery_does_not_imply_execution():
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
