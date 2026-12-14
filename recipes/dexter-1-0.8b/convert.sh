#!/usr/bin/env bash
set -euo pipefail
P="python -I"
$P "$LIB/fetch.py" "$RECIPE_SOURCE_REPO" "$RECIPE_SOURCE_REVISION" src
if [[ ! -d code/.git ]] || [[ "$(git -C code rev-parse HEAD)" != "$RECIPE_CODE_REVISION" ]]; then
  rm -rf code
  git init -q code
  git -C code fetch -q --depth 1 "https://github.com/${RECIPE_CODE_REPO}.git" "$RECIPE_CODE_REVISION"
  git -C code checkout -q FETCH_HEAD
fi
[[ "$(git -C code rev-parse HEAD)" == "$RECIPE_CODE_REVISION" ]]

rm -rf refs
DEXTER="$WORK/code" DEXTER_MODEL="$WORK/src" $P "$RECIPE_DIR/make_refs.py" --out refs --summary "$RESULTS/reference.json"

mkdir -p "$OUT/onnx"
$P "$RECIPE_DIR/export.py" --model src --out "$OUT/onnx" --variants $RECIPE_VARIANTS
$P "$RECIPE_DIR/parity.py" --refs refs --model src --onnx "$OUT/onnx" --variants $RECIPE_VARIANTS --out "$RESULTS/parity.json"

rm -rf fixtures js
mkdir -p fixtures js
$P "$RECIPE_DIR/host_check.py" --refs refs --fixtures fixtures --summary "$RESULTS/reference.json"
rm -rf host
cp -R "$RECIPE_DIR/host" host
(cd host && npm ci --silent --no-audit --no-fund && node player_test.mjs && node webgpu_test.mjs && node check.mjs "$WORK/fixtures" "$WORK/src/processor" "$WORK/js")
$P "$RECIPE_DIR/host_check.py" --refs refs --js js --out "$RESULTS/host.json"

$P "$RECIPE_DIR/assemble.py" --src src --out "$OUT" --recipe "$RECIPE_DIR" --variants $RECIPE_VARIANTS
$P "$RECIPE_DIR/card.py" --template "$RECIPE_DIR/card/README.md" --out "$OUT" --results "$RESULTS" --variants $RECIPE_VARIANTS
