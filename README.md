# PDC Assignment 2 — Food-101 on 2 GPUs + automated retraining (FA23-BCS-088)

A ResNet-50 food classifier (101 classes) fine-tuned on Kaggle with **GPU T4 x2**, served as a
FastAPI app in Docker on an AWS EC2 VM, and retrained + redeployed by **Jenkins** whenever a new
data batch is pushed to this repo.

```
push data/batch_XX.csv ─► GitHub webhook ─► Jenkins (EC2)
   ─► upload batch to Kaggle dataset ─► kaggle kernels push (train.py on T4 x2)
   ─► wait (queued/running, up to 12 h) ─► download model.pt + metrics.json
   ─► gate: new accuracy > running app's /accuracy ?
        yes ─► save checkpoint, docker build/push :build-N + :latest, replace container, "model deployed"
        no  ─► "model rejected", nothing changes
```

## Repository layout

| Path | What it is |
|---|---|
| `config/FA23-BCS-088.json` | my per-student config (seed + fractions) |
| `split.py` | instructor's split script (unchanged) → `train.txt` 70,700 / `test.txt` 20,200 |
| `data/` | data batches pushed by the grader (`batch_01.csv`: `image_id,label`) |
| `kaggle/train.py` | the Kaggle script: first run **or** retrain, picked automatically |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings (GPU, internet, 3 dataset sources) |
| `app/main.py` | FastAPI app: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU-only PyTorch image with `model/model.pt` + `model/metrics.json` baked in |
| `jenkins/build.sh` | the Jenkins "Execute shell" step |
| `jenkins/common.sh` | settings + helper functions used by both scripts |
| `jenkins/bootstrap.sh` | one-time Part-I run: first training, first deploy (`build-0`) |

## How training works (`kaggle/train.py`)

* **Same split as `split.py`** — the split function is copied in, using my seed, so the Kaggle run
  rebuilds exactly my `train.txt` / `test.txt` from Food-101's `meta/` folder. Images are read
  straight from the attached `dansbecker/food-101` dataset; nothing is downloaded.
* **First run** (checkpoint dataset has no `model.pt`): ImageNet-pretrained ResNet-50
  (`IMAGENET1K_V2`), new 101-class head, all 70,700 training images, 18 epochs, SGD + cosine LR,
  mixed precision (AMP), label smoothing 0.1.
* **Two GPUs**: every batch of 128 is split 64/64 across the two T4s with `nn.DataParallel`
  (data parallelism: each GPU holds a copy of the model, computes gradients on its half, gradients
  are summed on GPU 0). **Epoch 2 runs on one GPU only**, so the log and `metrics.json` contain a real
  1-GPU vs 2-GPU epoch time for the speedup section (epoch 1 is not used for timing because images
  are still coming from a cold disk cache).
* **Retrain** (checkpoint has `model.pt`): load it, train 5 epochs on the new batch rows (class taken
  from the `label` column; any test image is skipped) **plus 30,000 random `train.txt` images**, so the
  model does not forget classes that are not in the batch.
* **Accuracy** = top-1 on my `test.txt`, which is never trained on.
* `gpus` and `train_minutes` always describe the first full run (copied forward on retrains).

## Kaggle resources (all private)

| Kaggle name | Purpose |
|---|---|
| `<kaggle-user>/fa23-bcs-088-batches` | latest data batch (new version per Jenkins build) |
| `<kaggle-user>/fa23-bcs-088-checkpoint` | `model.pt` + `metrics.json` of the deployed model |
| `<kaggle-user>/pdc-a2-fa23-bcs-088-train` | the training kernel (`kaggle/`) |

## VM setup (EC2 t3a.medium, Ubuntu 26.04, 30 GB, Elastic IP 52.204.166.232, ports 8080 + 8000 open)

```bash
sudo apt update && sudo apt install -y docker.io git curl wget python3-pip fontconfig openjdk-21-jre-headless
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo apt install -y python3-venv && sudo python3 -m venv /opt/kaggle    # own venv: Debian's certifi blocks a system pip install
sudo /opt/kaggle/bin/pip install kaggle six && sudo ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle
# Jenkins (see https://www.jenkins.io/doc/book/installing/linux/ if the key URL changed)
sudo wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" | sudo tee /etc/apt/sources.list.d/jenkins.list
sudo apt update && sudo apt install -y jenkins
sudo usermod -aG docker jenkins && sudo usermod -aG docker ubuntu && sudo systemctl restart jenkins
```

## One-time Part-I run

```bash
git clone https://github.com/<github-user>/pdc-a2-fa23-bcs-088.git && cd pdc-a2-fa23-bcs-088
export KAGGLE_API_TOKEN=...      # kaggle.com → Settings → API → Generate New Token
export DOCKERHUB_TOKEN=...       # hub.docker.com → Account settings → Personal access tokens
bash jenkins/bootstrap.sh        # ~1 hour (+ any Kaggle queue time)
curl localhost:8000/accuracy
```

## Jenkins job (Freestyle project)

* **Source Code Management**: Git, this repo, branch `*/main`
* **Build Triggers**: GitHub hook trigger for GITScm polling
  (GitHub repo → Settings → Webhooks → `http://<ec2-ip>:8080/github-webhook/`, content type JSON)
* **Build Environment → Use secret text(s) or file(s)**:
  Secret text `KAGGLE_API_TOKEN`; Username and password (separated) `DOCKERHUB_USER` / `DOCKERHUB_TOKEN` (Docker Hub credential id `883127d7-7bb6-43f7-a5bb-c567454d46f2`)
* **Build step → Execute shell**: `bash jenkins/build.sh`
* **Security**: Authorization = "Logged-in users can do anything" + "Allow anonymous read access"

## Testing the loop

```bash
python3 split.py config/FA23-BCS-088.json <food-101 dir> .
( echo image_id,label; shuf -n 1000 --random-source=<(yes) train.txt | awk -F/ '{print $0","$1}' ) > data/batch_test.csv
git add data/batch_test.csv && git commit -m "test batch" && git push   # → Jenkins build starts
```

## API

```
GET  /accuracy -> {"accuracy": 0.8123, "model_version": "build-17", "trained_on_batch": "none",
                   "gpus": 2, "train_minutes": 58.4, "student_id": "FA23-BCS-088"}
POST /predict  (multipart, field "image") -> {"label": "apple_pie", "confidence": 0.93}
```
