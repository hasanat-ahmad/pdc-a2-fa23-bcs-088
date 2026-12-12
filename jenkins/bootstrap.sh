#!/usr/bin/env bash
# ONE-TIME Part-I run, done by hand on the VM before Jenkins takes over:
#   creates the two private Kaggle datasets, runs the first full training on T4 x2 (~1 hour),
#   saves the model to the checkpoint dataset, pushes :build-0 and :latest, starts the app.
# Needs in your shell: KAGGLE_API_TOKEN, DOCKERHUB_TOKEN (and KAGGLE_USER / DOCKERHUB_USER
# if they are not filled in common.sh).
set -euo pipefail
source "$(dirname "$0")/common.sh"

step "Creating private Kaggle datasets (skipped if they already exist)"
for ds in "$BATCH_DS" "$CKPT_DS"; do
    if kaggle datasets status "$ds" >/dev/null 2>&1; then
        echo "$ds already exists"
    else
        d="$UPLOAD_DIR/init-${ds#*/}"; rm -rf "$d"; mkdir -p "$d"
        echo "Placeholder. Filled by the Jenkins pipeline of pdc-a2-$ROLL." > "$d/README.md"
        dataset_meta "$d" "$ds"
        kaggle datasets create -p "$d"          # private by default
        wait_dataset_ready "$ds"
    fi
done

step "First full training run on Kaggle (no model.pt yet -> ImageNet start, all of train.txt)"
run_kernel_and_wait 720

step "Downloading the first model"
download_outputs
stamp_metrics "build-0"

step "Saving it as the first checkpoint"
upload_checkpoint "build-0 first full training"

step "Building, pushing and starting $IMAGE:build-0"
docker_build_push "build-0"
replace_container "build-0"
echo "Part-I model is live at $APP_URL"
