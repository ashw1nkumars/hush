#!/usr/bin/env bash
# Prep, train, evaluate and export in one resumable command. Finished stages are skipped, an interrupted
# training run continues from its last checkpoint.
#   NAME=full HOURS=4 DATA_DIR=... LIMIT=200 DEVICE=mps scripts/run_full.sh
set -euo pipefail
# empty arrays are expanded with the ${a[@]+...} form because macOS ships bash 3.2

cd "$(dirname "$0")/.."
NAME="${NAME:-full}"
HOURS="${HOURS:-4}"
RUNS_DIR="${RUNS_DIR:-runs}"
RUN="$RUNS_DIR/$NAME"
DATA_ARGS=()
[ -n "${DATA_DIR:-}" ] && DATA_ARGS=(--data-dir "$DATA_DIR")
LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")
DEVICE_ARGS=()
[ -n "${DEVICE:-}" ] && DEVICE_ARGS=(--device "$DEVICE")

HUSH="uv run hush"
mkdir -p "$RUN"

echo "== prep"
$HUSH prep ${DATA_ARGS[@]+"${DATA_ARGS[@]}"}

if [ -f "$RUN/done.json" ]; then
  echo "== train: already finished, skipping"
else
  echo "== train ($HOURS h budget)"
  $HUSH train --name "$NAME" --hours "$HOURS" --runs-dir "$RUNS_DIR" \
    ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"}
fi

if [ -f "$RUN/results.json" ]; then
  echo "== eval: results.json exists, skipping"
else
  echo "== eval"
  $HUSH eval --name "$NAME" --runs-dir "$RUNS_DIR" ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
fi

if [ -f "$RUN/export/weights.bin" ]; then
  echo "== export: weights.bin exists, skipping"
else
  echo "== export"
  $HUSH export --name "$NAME" --runs-dir "$RUNS_DIR"
fi

echo "== done: $RUN/results.json and $RUN/export"
