# RunPod Serverless воркер Wan 2.2 TI2V-5B. Веса НЕ кладутся в образ — они качаются
# при первом запуске на Network Volume (/runpod-volume/hf).
# torch закреплён (constraints.txt): без этого accelerate/diffusers тянут свежий torch под CUDA 13,
# который не стартует на драйверах RunPod.
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_ENABLE_HF_TRANSFER=1
WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install -c constraints.txt -r requirements.txt \
 && python -c "import torch; assert torch.__version__.startswith('2.8.0'), torch.__version__; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
 && python -c "from diffusers import AutoencoderKLWan, WanPipeline, WanImageToVideoPipeline; import runpod, ftfy, sentencepiece; print('imports ok')"
COPY handler.py .
CMD ["python", "-u", "handler.py"]
