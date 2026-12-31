import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

from android_world.env import env_launcher
from goals import facts
from google.protobuf.json_format import MessageToJson
from PIL import Image

from android_world_adapter.cold_start import clone_image
from android_world_adapter.launcher import emulator
from android_world_adapter.phone_tasks import _shell
from tests.goal_cases import read_facts
from tests.rollout_evidence import warm_up

out = Path("/lab/evidence")
out.mkdir()


def inventory(env):
    return {
        **read_facts(env, "files"),
        **read_facts(env, "transfer"),
        **facts("timeout", env),
    }


def capture(app, phase, state):
    stem = out / f"{app}-{phase}"
    Image.fromarray(state.pixels).save(stem.with_suffix(".png"))
    stem.with_suffix(".json").write_text(
        MessageToJson(state.forest, preserving_proto_field_name=True)
    )


profile = json.loads(Path(__file__).with_name("profile.json").read_text())
home = Path("/lab/avd")
home.mkdir()
source = Path("/source/AndroidWorldAvd.avd")
image = clone_image(source, home)
apk = Path("/aw/forwarder.apk").read_bytes()
assert (
    hashlib.sha256(apk).hexdigest()
    == "97a56a544e44d79f9b3181fc7dbdd72cffa908efd3d53c82afad1773061a350a"
)
with (
    patch(
        "android_env.wrappers.a11y_grpc_wrapper._get_accessibility_forwarder_apk",
        return_value=apk,
    ),
    emulator(
        avd=source.stem,
        avd_home=home,
        timeout=240,
        snapshot="create",
        console_port=5556,
        grpc_port=8556,
    ) as adb,
):
    env = env_launcher.load_and_setup_env(
        adb_path=adb, console_port=5556, grpc_port=8556
    )
    try:
        env.reset(go_home=True)
        env.hide_automation_ui()
        proof = warm_up(env, profile, capture, inventory)
        _shell(env, "sync")
    finally:
        env.close()
(out / "seed.json").write_text(
    json.dumps({"image": image, "profile": profile, "inventory": proof}, indent=2)
)
print("PREPARED", time.ctime())
