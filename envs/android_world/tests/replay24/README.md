# Reproducing the 24-decision experiment

Use a clean checkout and the AndroidWorld environment described in the main
README. The stage script needs the Python adapter dependencies. Live execution
also needs a matching Frida client and server. Keep the stage outside the checkout.
Do not apply the lookup-specific experiment patch to the default collector.

```sh
stage="$(mktemp -d)/replay"
sh envs/android_world/tests/replay24/stage.sh "$stage"
export PYTHONPATH="$stage/code${PYTHONPATH:+:$PYTHONPATH}"
export REPLAY_REVISION="$(cat "$stage/revision")"
python "$stage/driver/live.py" --check
```

The driver reads seven tasks from plan.csv, validates their goals, and uses the
same codec and allowed apps as warmup and offline receipt replay. Each task
gets four original slots, one replacement at most per environmental failure
and a total cap of eight attempts. The 24 decisions include termination.
The scheduler reserves all original slots. Training still stops early on an
ineligible member. Results of individual experiments never authorize export.

## Offline only

Keep completed jobs under DATA/jobs/<job>/out/g*/experiment.json with their
original episode directories and sidecars. Put immutable worker receipts under
DATA/shared/<worker>/receipts. Keep interrupted attempts outside jobs.
Each report needs a fresh output directory. No emulator, GPU or model server
is needed for either command.

```sh
python "$stage/driver/offline.py" "$DATA" "$stage/report" --partial
python "$stage/driver/local_replay.py" "$LOCAL11"
```

Use --partial for the original five completed jobs only. Omit it for a full
seven-task cohort. The offline report checks lossless frames, editor projection,
tree hashes, model receipts, IDs, sealed artifact inventories, terminal votes
and touch evidence. It reads the original ledger and never manufactures a new
score. Optional --processor /path/to/checkpoint uses local Transformers assets
to independently regenerate input IDs and decode output IDs on CPU. LOCAL11
is the separate emulator replay archive with audit.csv, window dumps, XML and
callback records. Its saved stability flags are observations, not a new video
audit. Neither archive is included.

## Isolated lab only

Use a disposable rooted Android 13 emulator with KVM, adb on PATH, console
5556 and gRPC 8556. Mount the staged code at /code, driver at /driver,
the matching Frida server at /driver/server, and the reviewed accessibility
APK at /aw/forwarder.apk. Set PYTHONPATH=/code and pass REPLAY_REVISION from
the host. The APK hash is checked by the driver. Use a fresh writable /lab.
Never point the probe at a shared device.

For an unprepared source, driver/seed.py clones a powered-off
/source/AndroidWorldAvd.avd into /lab/avd and verifies the warmup inventory.
Mount that prepared AVD as /source/AndroidWorldAvd.avd in each fresh run.
Snapshot builds a private task parent and forks each attempt from it.

Start the worker in the inference environment using the model manifest
described in the main README. Share an empty receipts directory with the
driver and mount the generated warmup.json. Use an assigned device only.

```sh
python -m android_world_adapter.thinker_worker "$MODEL" "$MANIFEST" /shared/receipts --device "$DEVICE" --warmup /warmup.json
```

Run one name per fresh lab, for example python /driver/live.py east.
The names are east, west, clock, worker_tabs2, display, network and contacts.
Archive /lab/out under the corresponding job before discarding the lab.
The machine image, checkpoint, manifest, APK, AVD, and server binary are
external inputs. Fresh model generations have independent seeds.

Use --historical to replay the previous configuration with zero replans and
the original foreground-only probe. The default uses the existing bounded
replan policy. A replan is excluded from training. Both modes retain the
single visual shift limit. Only the default records paired input windows
and joins the receiving channel to device evidence. An unresolved target
stays blocked. A delivered event cannot replace an execution callback.

Optional REPLAY_PROVIDERS is a space-separated list of provider process names
in the disposable lab. The existing update/batch probe does not observe every
write. A caller PID or a matching timestamp cannot identify the responsible
action. Observed unbound writes remain excluded. The same handoff audit runs
at sealing and during offline checks. Legacy logs cannot supply missing
input-window or write evidence retroactively.
