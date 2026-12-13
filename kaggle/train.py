"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-088). Runs on Kaggle with GPU T4 x2.

Two modes, picked automatically:
  * First run  - no model.pt in the checkpoint dataset yet:
                 ImageNet-pretrained ResNet-50, all of train.txt, FIRST_EPOCHS epochs.
                 Epoch 2 runs on ONE GPU and every other epoch on TWO GPUs (nn.DataParallel),
                 so both epoch times are measured for the speedup section. (Epoch 1 is
                 skipped for timing because the images are still being read from a cold disk.)
  * Retrain    - the checkpoint dataset has a model.pt:
                 load it and train RETRAIN_EPOCHS epochs on the new batch rows
                 plus 30,000 random train.txt images (so old classes are not forgotten).

Outputs (in /kaggle/working): model.pt and metrics.json.
Accuracy is always top-1 accuracy on OUR test.txt (never trained on).
"""
import csv
import json
import math
import os
import random
import subprocess
import time
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

START = time.time()

# ---- settings (from config/FA23-BCS-088.json) ----
STUDENT_ID = "FA23-BCS-088"
SEED = 1981056175
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

FIRST_EPOCHS = 18          # 15-20 required; ~45-55 min on T4 x2
FIRST_LR = 0.03
RETRAIN_EPOCHS = 5
RETRAIN_LR = 0.003
RETRAIN_OLD_IMAGES = 30000
BATCH_SIZE = 128           # split 64 + 64 across the two GPUs
WORKERS = os.cpu_count() or 4

INPUT = Path("/kaggle/input")
BATCH_DATASET = "fa23-bcs-088-batches"   # Jenkins uploads the new data/*.csv here
OUT = Path("/kaggle/working")
UNZIP_DIR = Path("/tmp/food101")          # temp disk, NOT /kaggle/working (that would become output)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def log(*parts):
    print(f"[{time.time() - START:7.1f}s]", *parts, flush=True)


# ---------------------------------------------------------------- finding inputs
def walk_inputs(max_depth=5):
    """Walk /kaggle/input but never descend into the 101k-image folder."""
    for root, dirs, files in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        dirs[:] = [d for d in dirs if d != "images" and depth < max_depth]
        yield Path(root), dirs, files


def find_food_root():
    """dansbecker/food-101 is ONE file, food-101.zip (5 GB), which Kaggle does not unzip.
    Unzip it once into the session's temp disk (still on Kaggle, nothing is downloaded),
    then return the folder that contains meta/ and images/."""
    def search(base):
        for root, dirs, files in os.walk(base):
            depth = len(Path(root).relative_to(base).parts)
            dirs[:] = [d for d in dirs if d != "images" and depth < 5]
            if Path(root).name == "meta" and "classes.txt" in files and (Path(root).parent / "images").is_dir():
                return Path(root).parent
        return None

    found = search(INPUT)                      # in case the dataset is ever provided unzipped
    if found:
        return found
    zips = find_files(lambda f: f.lower().endswith(".zip") and "food" in f.lower())
    if not zips:
        raise SystemExit("Food-101 not found: add dansbecker/food-101 to dataset_sources")
    found = search(UNZIP_DIR) if UNZIP_DIR.exists() else None
    if not found:
        log(f"unzipping {zips[0]} -> {UNZIP_DIR} ...")
        UNZIP_DIR.mkdir(parents=True, exist_ok=True)
        if subprocess.run(["unzip", "-q", "-o", str(zips[0]), "-d", str(UNZIP_DIR)]).returncode != 0:
            with zipfile.ZipFile(zips[0]) as z:          # fallback if `unzip` is missing
                z.extractall(UNZIP_DIR)
        # the zip may hold another archive (e.g. the original food-101.tar.gz): unpack those too
        for _ in range(3):
            inner = [p for p in UNZIP_DIR.rglob("*")
                     if p.is_file() and p.name.lower().endswith((".tar.gz", ".tgz", ".tar", ".zip"))]
            if not inner:
                break
            for a in inner:
                log(f"unpacking inner archive {a.name} ({a.stat().st_size / 1e9:.1f} GB) ...")
                if a.name.lower().endswith(".zip"):
                    ok = subprocess.run(["unzip", "-q", "-o", str(a), "-d", str(a.parent)]).returncode == 0
                else:
                    ok = subprocess.run(["tar", "-xf", str(a), "-C", str(a.parent)]).returncode == 0
                if not ok:
                    raise SystemExit(f"could not unpack {a}")
                a.unlink()                               # free the disk space
        log("unpack done")
        found = search(UNZIP_DIR)
    if not found:
        listing = sorted(str(p.relative_to(UNZIP_DIR)) for p in UNZIP_DIR.rglob("*") if "images/" not in str(p))[:60]
        raise SystemExit(f"meta/classes.txt not found inside {zips[0]}; unpacked contents: {listing}")
    return found


def find_files(match):
    return sorted(root / f for root, _, files in walk_inputs() for f in files if match(f))


# ---------------------------------------------------------------- same split as split.py
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ---------------------------------------------------------------- data
class FoodImages(Dataset):
    def __init__(self, items, image_dir, tfm):
        self.items, self.image_dir, self.tfm = items, image_dir, tfm   # items: [(image_id, class_idx)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, label = self.items[i]
        img = Image.open(self.image_dir / f"{image_id}.jpg").convert("RGB")
        return self.tfm(img), label


train_tfm = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tfm = transforms.Compose([      # the web app uses exactly this
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def loader(items, image_dir, tfm, shuffle, batch_size=BATCH_SIZE):
    return DataLoader(FoodImages(items, image_dir, tfm), batch_size=batch_size, shuffle=shuffle,
                      num_workers=WORKERS, pin_memory=True, drop_last=shuffle,
                      persistent_workers=True, prefetch_factor=4)


# ---------------------------------------------------------------- model
def build_model(num_classes, pretrained):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def train_epochs(base, train_loader, epochs, lr, one_gpu_epoch=None):
    """Train `base`. Every epoch runs on both GPUs (nn.DataParallel) except `one_gpu_epoch`,
    which runs on GPU 0 only, for the speedup measurement. Returns [(epoch, gpus_used, seconds)]."""
    params_decay = [p for n, p in base.named_parameters() if p.ndim > 1]
    params_no_decay = [p for n, p in base.named_parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": params_decay, "weight_decay": 1e-4},
                           {"params": params_no_decay, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)
    steps = epochs * len(train_loader)
    warmup = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    gpus_available = torch.cuda.device_count()
    times = []

    for epoch in range(1, epochs + 1):
        use_two = gpus_available >= 2 and epoch != one_gpu_epoch
        model = nn.DataParallel(base) if use_two else base   # DataParallel: split each batch across GPUs
        model.train()
        torch.cuda.synchronize()
        t0 = time.time()
        seen, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += y.numel()
            correct += (out.argmax(1) == y).sum().item()
            loss_sum += loss.item() * y.numel()
        torch.cuda.synchronize()
        secs = time.time() - t0
        gpus_used = 2 if use_two else 1
        times.append((epoch, gpus_used, secs))
        log(f"epoch {epoch}/{epochs}  gpus={gpus_used}  time={secs:.1f}s  "
            f"loss={loss_sum / seen:.3f}  train_acc={correct / seen:.4f}  "
            f"img/s={seen / secs:.0f}")
    return times


@torch.no_grad()
def evaluate(base, test_loader):
    model = nn.DataParallel(base) if torch.cuda.device_count() >= 2 else base
    model.eval()
    correct = total = 0
    for x, y in test_loader:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


# ---------------------------------------------------------------- main
def main():
    n_gpu = torch.cuda.device_count()
    log(f"GPU count: {n_gpu}", [torch.cuda.get_device_name(i) for i in range(n_gpu)])
    log(f"CPU workers: {WORKERS}")
    if n_gpu == 0:
        raise SystemExit("No GPU - set the accelerator to NvidiaTeslaT4 (GPU T4 x2)")

    food = find_food_root()
    image_dir = food / "images"
    log("Food-101 at", food)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cls_idx = {c: i for i, c in enumerate(classes)}

    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    to_item = lambda image_id: (image_id, cls_idx[image_id.split("/")[0]])
    test_items = [to_item(i) for i in test_ids]

    ckpts = find_files(lambda f: f == "model.pt")
    first_run = not ckpts

    if first_run:
        log("MODE: first run (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        base = build_model(len(classes), pretrained=True)
        train_items = [to_item(i) for i in train_ids]
        epochs, lr, batch_name = FIRST_EPOCHS, FIRST_LR, "none"
        one_gpu_epoch = 2              # epoch 2 on 1 GPU, all others on 2 GPUs (speedup measurement)
        old_metrics = {}
    else:
        ckpt_path = ckpts[0]
        log("MODE: retrain, loading", ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        assert ckpt["classes"] == classes, "class list mismatch"
        base = build_model(len(classes), pretrained=False)
        base.load_state_dict(ckpt["state_dict"])
        mfile = ckpt_path.parent / "metrics.json"
        old_metrics = json.loads(mfile.read_text()) if mfile.exists() else {}
        log("previous metrics:", old_metrics)

        batch_files = [p for p in find_files(lambda f: f.endswith(".csv")) if BATCH_DATASET in str(p)]
        if not batch_files:
            raise SystemExit(f"Retrain mode but no .csv found in the {BATCH_DATASET} dataset")
        batch_file = batch_files[-1]
        batch_name = batch_file.stem
        test_set = set(test_ids)
        batch_items = []
        with open(batch_file, newline="") as f:
            for row in csv.DictReader(f):
                image_id, label = row["image_id"].strip(), row["label"].strip()
                if image_id in test_set:              # never train on test images
                    continue
                if label in cls_idx and (image_dir / f"{image_id}.jpg").exists():
                    batch_items.append((image_id, cls_idx[label]))   # class comes from the label column
        log(f"batch {batch_name}: {len(batch_items)} usable rows from {batch_file}")
        rng = random.Random(batch_name)
        old = rng.sample(train_ids, min(RETRAIN_OLD_IMAGES, len(train_ids)))
        train_items = batch_items + [to_item(i) for i in old]
        epochs, lr, one_gpu_epoch = RETRAIN_EPOCHS, RETRAIN_LR, None

    base = base.cuda().to(memory_format=torch.channels_last)
    train_loader = loader(train_items, image_dir, train_tfm, shuffle=True)
    test_loader = loader(test_items, image_dir, eval_tfm, shuffle=False, batch_size=256)
    log(f"training on {len(train_items)} images for {epochs} epochs")

    times = train_epochs(base, train_loader, epochs, lr, one_gpu_epoch=one_gpu_epoch)
    acc = evaluate(base, test_loader)
    minutes = round((time.time() - START) / 60, 1)
    log(f"TEST top-1 accuracy = {acc:.4f}   (total {minutes} min)")

    torch.save({"arch": "resnet50", "classes": classes,
                "state_dict": {k: v.cpu() for k, v in base.state_dict().items()}},
               OUT / "model.pt")

    one = [s for _, g, s in times if g == 1]
    two = [s for e, g, s in times if g == 2 and e != 1]   # skip cold-cache epoch 1
    metrics = {
        "accuracy": round(acc, 4),
        "model_version": time.strftime("kaggle-%Y%m%d-%H%M%S"),   # Jenkins overwrites with build-N
        "trained_on_batch": batch_name,
        # gpus / train_minutes always describe the FIRST full training run
        "gpus": old_metrics.get("gpus", n_gpu) if not first_run else n_gpu,
        "train_minutes": old_metrics.get("train_minutes", minutes) if not first_run else minutes,
        "student_id": STUDENT_ID,
        # extra info for the report (the app only returns the six fields above)
        "this_run_minutes": minutes,
        "this_run_mode": "first" if first_run else "retrain",
        "this_run_epoch_seconds": [round(sec, 1) for _, _, sec in times],
        # 1-GPU vs 2-GPU timings come from the first run only
        "epoch_seconds_1gpu": (round(one[0], 1) if one else None) if first_run else old_metrics.get("epoch_seconds_1gpu"),
        "epoch_seconds_2gpu": (round(sum(two) / len(two), 1) if two else None) if first_run else old_metrics.get("epoch_seconds_2gpu"),
        "first_run_minutes": minutes if first_run else old_metrics.get("first_run_minutes"),
    }
    if first_run and one and two:
        metrics["speedup_2gpu"] = round(one[0] / metrics["epoch_seconds_2gpu"], 2)
    else:
        metrics["speedup_2gpu"] = old_metrics.get("speedup_2gpu")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics.json:", json.dumps(metrics))


if __name__ == "__main__":
    main()
