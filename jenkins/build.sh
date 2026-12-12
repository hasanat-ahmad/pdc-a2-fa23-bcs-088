#!/usr/bin/env bash
# Jenkins "Execute shell" build step for pdc-a2-fa23-bcs-088.
# Triggered by the GitHub webhook on every push:
#   new data batch -> Kaggle retrain on T4 x2 -> accuracy gate -> deploy or reject
set -euo pipefail
source "$(dirname "$0")/common.sh"

# ---------------------------------------------------------------- (1) find the new batch
step "1. Looking for a data batch in the latest commit"
git log -1 --oneline
BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n1 || true)"
if [ -z "$BATCH_FILE" ]; then
    echo "No new or changed data/*.csv in this commit - nothing to retrain. Stopping here."
    exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
echo "Batch file: $BATCH_FILE  ($(($(wc -l < "$BATCH_FILE") - 1)) rows)  -> batch name: $BATCH_NAME"

step "1b. Uploading $BATCH_NAME as a new version of $BATCH_DS"
BDIR="$UPLOAD_DIR/batches"
rm -rf "$BDIR"; mkdir -p "$BDIR"
cp "$BATCH_FILE" "$BDIR/"
dataset_meta "$BDIR" "$BATCH_DS"
kaggle datasets version -p "$BDIR" -m "$BATCH_NAME (Jenkins build #$BUILD_NUMBER)"
wait_dataset_ready "$BATCH_DS"

# ---------------------------------------------------------------- (2)+(3) retrain on Kaggle
step "2. Starting retraining on Kaggle (GPU T4 x2)"
run_kernel_and_wait 720      # 12 hours: Kaggle may queue GPU runs; fail only on a Kaggle error

# ---------------------------------------------------------------- (4) download
step "4. Downloading model.pt and metrics.json"
download_outputs
NEW_ACC="$(json_field "$MODEL_DIR/metrics.json" accuracy)"

# ---------------------------------------------------------------- gate
step "5. Gate: new model vs the running app"
OLD_ACC="$(curl -sf -m 10 "$APP_URL/accuracy" | json_field - accuracy 2>/dev/null || echo 0)"
echo "running app accuracy : $OLD_ACC"
echo "new model accuracy   : $NEW_ACC"

if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$NEW_ACC" "$OLD_ACC"; then
    TAG="build-$BUILD_NUMBER"
    stamp_metrics "$TAG" "$BATCH_NAME"

    step "6. Better -> saving checkpoint to $CKPT_DS"
    upload_checkpoint "$TAG $BATCH_NAME acc=$NEW_ACC"

    step "7. Building and pushing $IMAGE:$TAG and :latest"
    docker_build_push "$TAG"

    step "8. Replacing the running container"
    replace_container "$TAG"
    echo "model deployed  ($OLD_ACC -> $NEW_ACC, image $IMAGE:$TAG)"
else
    echo "model rejected  (new $NEW_ACC is not better than running $OLD_ACC; nothing deployed)"
fi
