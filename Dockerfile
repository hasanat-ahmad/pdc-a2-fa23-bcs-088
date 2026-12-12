# Food-101 classifier API - PDC Assignment 2 (FA23-BCS-088)
# The trained model (model/model.pt) and its metrics (model/metrics.json) are baked into
# the image, so /accuracy always describes the model that is actually being served.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/srv/model

WORKDIR /srv

# CPU-only PyTorch keeps the image small (no CUDA libraries needed for serving)
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY app/ app/
COPY model/model.pt model/metrics.json model/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
