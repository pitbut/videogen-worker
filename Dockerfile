# RunPod Serverless воркер Wan 2.2 TI2V-5B. Веса НЕ кладутся в образ — они качаются
# при первом запуске на Network Volume (/runpod-volume/hf), образ остаётся ~8 ГБ.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_ENABLE_HF_TRANSFER=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY handler.py .
CMD ["python", "-u", "handler.py"]
