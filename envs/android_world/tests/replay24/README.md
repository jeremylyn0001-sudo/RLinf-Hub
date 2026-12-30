# Seven-task snapshot replay

This directory holds the evaluation driver for the 24-decision experiment.
The normal collector shares the decision budget, surface projection and
evidence hooks. Only the isolated experiment installs the target resolver
and the simultaneous-label completion prompt. This prompt assumes the seven
visual lookup goals in driver/plan.csv and is unsuitable for general tasks.
The window delivery diagnostics in ../callback_evidence.py are offline only.

To stage from the repository root in a disposable directory:

```sh
export REPLAY_REVISION="$(git rev-parse HEAD)"
stage="$(mktemp -d)"
cp -R envs/android_world "$stage/code"
(cd "$stage" && git apply code/tests/replay24/experiment.patch)
```

Use the isolated AndroidWorld lab image with the staged code on PYTHONPATH,
the driver directory at /driver, matching Frida client and server
(/driver/server), a disposable rooted emulator on port 5556, the prepared
/source/AndroidWorldAvd.avd, /aw/forwarder.apk, an empty writable /lab and
the existing local inference worker at /shared/receipts. Pass REPLAY_REVISION
to the container. Run one name per fresh lab, e.g. python /driver/live.py east.
The probe starts on the emulator and changes its tracing state. Never run
against a shared device. The repository does not bundle images or weights.

Each plan uses four slots, at most one environmental replacement per slot,
and 24 decisions including termination. Keep original and replacement
artifacts separate. A delivered tap, stable frame or changed business value
alone cannot establish a clean episode. See ../ROLLOUT_EVIDENCE.md for the
separate local replay of blocked steps.
