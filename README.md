# videogen-worker

RunPod Serverless воркер для video.robutpit.com: Wan 2.2 TI2V-5B (текст→видео, картинка→видео) через diffusers.

- Веса не входят в образ: при первом старте качаются в `/runpod-volume/hf` (Network Volume ≥ 50 ГБ).
- GPU < 40 ГБ — выгрузка частей модели на CPU, ≥ 40 ГБ — всё в видеопамяти (`OFFLOAD=1` форсирует выгрузку).
- Вход: `mode` (t2v|i2v), `prompt`, `negative_prompt`, `width`, `height`, `num_frames`, `steps`, `seed`, `image_b64`, `callback_url`.
- Готовый mp4 POST-ом уходит на `callback_url`; если не удалось — возвращается в `output.video_b64`.
