#!/usr/bin/env bash
# Shared settings + helpers for build.sh (Jenkins) and bootstrap.sh (one-time Part-I run).
# Secrets are NOT stored here: KAGGLE_API_TOKEN, DOCKERHUB_USER and DOCKERHUB_TOKEN come
# from Jenkins Credentials (or from your own shell when running bootstrap.sh).

ROLL="fa23-bcs-088"
KAGGLE_USER="${KAGGLE_USER:-hasanatahmad088}"
DOCKERHUB_USER="${DOCKERHUB_USER:-hasanat88}"

BATCH_DS="$KAGGLE_USER/$ROLL-batches"          # private dataset: the latest data batch
CKPT_DS="$KAGGLE_USER/$ROLL-checkpoint"        # private dataset: model.pt + metrics.json
KERNEL="$KAGGLE_USER/pdc-a2-$ROLL-train"       # kaggle/train.py
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
CONTAINER="food101"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPLOAD_DIR="$REPO_DIR/.kaggle_upload"
MODEL_DIR="$REPO_DIR/model"

step() { echo; echo "========== $* =========="; }

# write dataset-metadata.json into a folder so it can be uploaded as dataset $2
dataset_meta() {
    cat > "$1/dataset-metadata.json" <<EOF
{"title": "${2#*/}", "id": "$2", "licenses": [{"name": "CC0-1.0"}]}
EOF
}

# wait until `kaggle datasets status` says ready (max ~10 min)
wait_dataset_ready() {
    local ds="$1" st=""
    for _ in $(seq 1 60); do
        st="$(kaggle datasets status "$ds" 2>&1 | tail -n1 || true)"
        echo "dataset $ds status: $st"
        if echo "$st" | grep -qi "ready"; then return 0; fi
        if echo "$st" | grep -qi "error"; then echo "dataset processing failed"; return 1; fi
        sleep 10
    done
    echo "dataset $ds was not ready after 10 minutes"; return 1
}

# push kaggle/ (train.py + kernel-metadata.json) on GPU T4 x2 and wait for it to finish.
# Kaggle may queue GPU runs, so we keep waiting while the run is queued or running
# (up to $1 minutes) and fail ONLY when Kaggle itself reports error/cancel for the run.
# A CLI/network hiccup during polling is retried, never treated as a failed run.
run_kernel_and_wait() {
    local timeout_min="$1" out version target raw st
    out="$(kaggle kernels push -p "$REPO_DIR/kaggle" --accelerator NvidiaTeslaT4 2>&1)"
    echo "$out"
    echo "$out" | grep -q "successfully" || { echo "kernel push failed"; return 1; }
    version="$(echo "$out" | sed -n 's/.*Kernel version \([0-9][0-9]*\) successfully.*/\1/p' | head -n1)"
    target="$KERNEL${version:+/$version}"
    echo "polling $target every 60 s (waiting up to ${timeout_min} min while queued/running)"
    local deadline=$(( SECONDS + timeout_min * 60 )) last=""
    sleep 30
    while true; do
        raw="$(kaggle kernels status "$target" 2>&1 || true)"
        # the real run state is only the text inside: ... has status "<STATE>"
        st="$(echo "$raw" | sed -n 's/.*has status "\([^"]*\)".*/\1/p' | head -n1 | tr '[:upper:]' '[:lower:]')"
        if [ -z "$st" ]; then
            echo "$(date '+%F %T')  could not read status (will retry): $(echo "$raw" | tail -n1)"
        else
            [ "$st" != "$last" ] && echo "$(date '+%F %T')  Kaggle status: $st" && last="$st"
            case "$st" in
                *complete*) echo "Kaggle run finished"; return 0 ;;
                *error*|*cancel*)
                    echo "$raw"
                    echo "Kaggle reported the run as $st - last lines of the log:"
                    kaggle kernels output "$KERNEL" -p "$UPLOAD_DIR/failed_log" -o -q >/dev/null 2>&1 || true
                    tail -n 40 "$UPLOAD_DIR"/failed_log/*.log 2>/dev/null || true
                    return 1 ;;
            esac
        fi
        if (( SECONDS >= deadline )); then echo "TIMEOUT: Kaggle run not finished after ${timeout_min} min"; return 1; fi
        sleep 60
    done
}

download_outputs() {
    rm -rf "$MODEL_DIR"; mkdir -p "$MODEL_DIR"
    kaggle kernels output "$KERNEL" -p "$MODEL_DIR" -o --file-pattern '^(model\.pt|metrics\.json)$' \
        || kaggle kernels output "$KERNEL" -p "$MODEL_DIR" -o
    [ -s "$MODEL_DIR/model.pt" ] && [ -s "$MODEL_DIR/metrics.json" ] \
        || { echo "model.pt / metrics.json missing from kernel output"; ls -la "$MODEL_DIR"; return 1; }
    ls -la "$MODEL_DIR"
    cat "$MODEL_DIR/metrics.json"
}

# set model_version (and optionally trained_on_batch) in model/metrics.json
stamp_metrics() {
    python3 - "$MODEL_DIR/metrics.json" "$1" "${2:-}" <<'PY'
import json, sys
path, version, batch = sys.argv[1], sys.argv[2], sys.argv[3]
m = json.load(open(path))
m["model_version"] = version
if batch:
    m["trained_on_batch"] = batch
json.dump(m, open(path, "w"), indent=2)
print("metrics.json ->", {k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")})
PY
}

upload_checkpoint() {
    local dir="$UPLOAD_DIR/checkpoint"
    rm -rf "$dir"; mkdir -p "$dir"
    cp "$MODEL_DIR/model.pt" "$MODEL_DIR/metrics.json" "$dir/"
    dataset_meta "$dir" "$CKPT_DS"
    kaggle datasets version -p "$dir" -m "$1"
    wait_dataset_ready "$CKPT_DS"
}

docker_build_push() {
    local tag="$1"
    echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
    docker build -t "$IMAGE:$tag" -t "$IMAGE:latest" "$REPO_DIR"
    docker push "$IMAGE:$tag"
    docker push "$IMAGE:latest"
}

replace_container() {
    local tag="$1"
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:$tag"
    for _ in $(seq 1 60); do       # wait up to ~2 min for the model to load
        if curl -sf -m 5 "$APP_URL/accuracy"; then echo; return 0; fi
        sleep 2
    done
    echo "app did not come up"; docker logs --tail 50 "$CONTAINER"; return 1
}

json_field() {  # json_field <file-or-> <key>
    python3 -c 'import json,sys; f=sys.argv[1]; d=json.load(sys.stdin if f=="-" else open(f)); print(d[sys.argv[2]])' "$1" "$2"
}
