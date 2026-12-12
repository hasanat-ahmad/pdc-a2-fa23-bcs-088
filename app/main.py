"""Food-101 classifier API (PDC Assignment 2, FA23-BCS-088).

GET  /accuracy  -> metrics of the model inside this image (read from metrics.json)
POST /predict   -> multipart form, file field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
METRIC_FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---- load once at startup ----
metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = ckpt["classes"]
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
del ckpt

# must match eval_tfm in kaggle/train.py
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

app = FastAPI(title="Food-101 classifier", version=str(metrics.get("model_version")))


@app.get("/")
def root():
    return {"service": "food101", "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: metrics[k] for k in METRIC_FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    with torch.inference_mode():
        probs = torch.softmax(model(preprocess(img).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
