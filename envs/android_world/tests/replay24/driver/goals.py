import json
import time
from pathlib import Path

from android_world_adapter.phone_tasks import _foreground, _shell
from tests.goal_cases import contacts
from tests.rollout_evidence import _active

PLAN = json.loads(Path(__file__).with_name("plan.json").read_bytes())
GOALS = {
    k: "Locate "
    + ", ".join(v[2])
    + ". Leave the screen showing all these labels. Do not change any saved data or settings."
    for k, v in PLAN.items()
}
BLOCKED = set()


def facts(n, env):
    return {
        "protected": _shell(
            env,
            r"cd /sdcard/Download && find . -type f -exec sha256sum {} \; | sort; settings get system screen_off_timeout; settings get global wifi_on; settings get system next_alarm_formatted",
        ).strip(),
        "contacts": contacts(env) if n == "contacts" else [],
    }


def labels(env):
    ns = _active(env.get_state(wait_to_stabilize=False).forest)
    if not ns:
        raise ValueError("empty active window")
    return sorted({s for v in ns for s in [v.text, v.content_description] if s})


def setup(n, env):
    if n in ("east", "west"):
        for name in [
            "East/Travel/Bus-32",
            "East/Travel/Rail-57",
            "West/Hotel/Meal-11",
            "West/Hotel/Room-88",
            "East/Hotel/Room-99",
            "West/Travel/Taxi-64",
        ]:
            p = "/sdcard/Download/Receipts/" + name + ".txt"
            _shell(
                env,
                f"mkdir -p $(dirname {p});echo {name} > {p};am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file://{p}",
            )
    if n == "contacts":
        uri = "content://com.android.contacts/"
        if not any("Shadow" in x for x in contacts(env)):
            _shell(
                env,
                "content insert --uri "
                + uri
                + "raw_contacts --bind account_type:n: --bind account_name:n:",
            )
            import re

            idx = max(
                map(
                    int,
                    re.findall(
                        r"_id=(\d+)",
                        _shell(
                            env,
                            "content query --uri "
                            + uri
                            + "raw_contacts --projection _id",
                        ),
                    ),
                )
            )
            _shell(
                env,
                f"content insert --uri {uri}data --bind raw_contact_id:i:{idx} --bind mimetype:s:vnd.android.cursor.item/name --bind data1:s:Shadow",
            )
        if not any("Shadow" in x for x in contacts(env)):
            raise ValueError("contact fixture")
    launch, _route, _goal = PLAN[n]
    _shell(env, "am start -W -f 0x10008000 -a " + launch)
    time.sleep(1)
    if n == "display":
        _shell(env, "input swipe 550 1820 550 550 420")
    if n == "contacts":
        for text in ["Don’t allow", "Highlights"]:
            time.sleep(0.8)
            m = [
                x.bounds_in_screen
                for x in _active(env.get_state(wait_to_stabilize=False).forest)
                if text in (x.text, x.content_description)
            ]
            if len(m) == 1:
                b = m[0]
                _shell(
                    env,
                    f"input tap {(b.left + b.right) // 2} {(b.top + b.bottom) // 2}",
                )
    time.sleep(1)
    print("INITIAL", n, labels(env)[:40], flush=True)


def primary(n, env):
    return set(PLAN[n][2]).issubset(labels(env))


def judge(n, env, before, evidence):
    import xml.etree.ElementTree as ET

    checks = []
    for _ in range(2):
        xml = _shell(
            env,
            "rm -f /data/local/tmp/vp7.xml; uiautomator dump /data/local/tmp/vp7.xml >/dev/null && cat /data/local/tmp/vp7.xml",
        )
        if not xml.strip():
            return "unknown"
        tree = ET.fromstring(xml)
        visible = sorted(
            {
                x.get(k)
                for x in tree.iter("node")
                for k in ("text", "content-desc")
                if x.get(k)
            }
        )
        checks.append(
            {"labels": visible, "package": _foreground(env), "state": facts(n, env)}
        )
    evidence.update(checks=checks)
    if (
        checks[0] != checks[1]
        or not checks[0]["labels"]
        or checks[0]["state"] != before
    ):
        return "unknown"
    return "completed" if all(t in checks[0]["labels"] for t in PLAN[n][2]) else "miss"
