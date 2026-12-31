#!/bin/sh
# Run from the checked-out repository root, with a new output directory.
set -eu
stage=${1:?new staging directory}
src=envs/android_world
mkdir "$stage"
git rev-parse HEAD > "$stage/revision"
cp -R "$src" "$stage/code"
cd "$stage"
git apply code/tests/replay24/experiment.patch
cp -R code/tests/replay24/driver driver
cp code/tests/provider_probe.js driver/
export PYTHONPATH="$PWD/code:$PWD/driver${PYTHONPATH:+:$PYTHONPATH}"
python driver/recipe.py > warmup.json
