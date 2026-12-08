"""RunPod Serverless воркер: Wan 2.2 TI2V-5B (текст→видео и картинка→видео) через diffusers.

Модель кэшируется на Network Volume (/runpod-volume/hf), поэтому скачивается один раз (~32 ГБ).
Вход (job["input"]):
  mode: "t2v" | "i2v", prompt, negative_prompt, width, height, num_frames (4k+1), steps, seed,
  image_b64 (для i2v), callback_url (куда POST-ом отправить mp4), guidance (по умолчанию 5.0)
Выход: {"uploaded": true, "seconds": ...} или {"video_b64": ...} если загрузка не удалась.
"""
import base64, io, os, tempfile, time, traceback

VOL = "/runpod-volume"
if os.path.isdir(VOL):
    os.environ.setdefault("HF_HOME", f"{VOL}/hf")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import requests
import runpod
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video
from PIL import Image

MODEL = os.environ.get("MODEL_ID", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
DEFAULT_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
               "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
               "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

t0 = time.time()
vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
t2v = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
i2v = WanImageToVideoPipeline.from_pretrained(
    MODEL, vae=vae, transformer=t2v.transformer, text_encoder=t2v.text_encoder, tokenizer=t2v.tokenizer,
    scheduler=t2v.scheduler, torch_dtype=torch.bfloat16)

# VAE декодирует 720p-ролик целиком; без тайлов на 24 ГБ — нехватка памяти (проверено на RTX 4090)
vae.enable_tiling()

vram = torch.cuda.get_device_properties(0).total_memory / 2**30
# 24 ГБ (RTX 4090/A5000) — выгрузка частей на CPU, 40+ ГБ — всё в видеопамяти
OFFLOAD = vram < 40 or os.environ.get("OFFLOAD") == "1"
_active = [None]


def pick(pipe):
    """Конвейеры делят веса; хуки выгрузки на CPU ставим на тот, что нужен сейчас."""
    if OFFLOAD and _active[0] is not pipe:
        pipe.enable_model_cpu_offload()
        _active[0] = pipe
    return pipe


if OFFLOAD:
    pick(t2v)
    mode_info = "cpu-offload"
else:
    t2v.to("cuda")
    i2v.to("cuda")
    mode_info = "full-gpu"
print(f"[worker] модель загружена за {time.time() - t0:.0f} с, GPU {torch.cuda.get_device_name(0)} "
      f"{vram:.0f} ГБ, {mode_info}", flush=True)


def handler(job):
    inp = job["input"]
    t = time.time()
    stage = "подготовка"
    torch.cuda.reset_peak_memory_stats()
    try:
        w, h = int(inp.get("width", 1280)), int(inp.get("height", 704))
        frames = int(inp.get("num_frames", 121))
        frames = max(5, min(121, frames // 4 * 4 + 1))
        steps = max(10, min(60, int(inp.get("steps", 50))))
        g = torch.Generator("cpu").manual_seed(int(inp.get("seed", 0)))
        kw = dict(prompt=inp["prompt"], negative_prompt=inp.get("negative_prompt") or DEFAULT_NEG,
                  height=h, width=w, num_frames=frames, num_inference_steps=steps,
                  guidance_scale=float(inp.get("guidance", 5.0)), generator=g)
        stage = "генерация"
        if inp.get("mode") == "i2v":
            img = Image.open(io.BytesIO(base64.b64decode(inp["image_b64"]))).convert("RGB").resize((w, h))
            frames_out = pick(i2v)(image=img, **kw).frames[0]
        else:
            frames_out = pick(t2v)(**kw).frames[0]
        stage = "кодирование mp4"
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            export_to_video(frames_out, f.name, fps=24)
            data = open(f.name, "rb").read()
        secs = round(time.time() - t, 1)
        print(f"[worker] {inp.get('mode')} {w}x{h} {frames}f {steps}st — {secs} с, {len(data) // 1024} КБ", flush=True)
        cb = inp.get("callback_url")
        if cb:
            for attempt in range(3):
                try:
                    r = requests.post(cb, data=data, headers={"Content-Type": "video/mp4"}, timeout=120)
                    if r.status_code < 300:
                        return {"uploaded": True, "seconds": secs}
                    print("[worker] callback", r.status_code, r.text[:200], flush=True)
                    if r.status_code in (403, 409):
                        break
                except Exception as e:
                    print("[worker] callback error", repr(e), flush=True)
                time.sleep(3)
        # запасной путь: сайт заберёт видео из output (RunPod ограничивает размер ответа, 720p×5 с ≈ 2–6 МБ)
        return {"uploaded": False, "seconds": secs, "video_b64": base64.b64encode(data).decode()}
    except Exception as e:
        traceback.print_exc()
        mem = f"{torch.cuda.max_memory_allocated() / 2**30:.1f}/{vram:.0f} ГБ"
        return {"error": f"[{stage}, {mode_info}, пик {mem}] {type(e).__name__}: {e}"[:500]}
    finally:
        torch.cuda.empty_cache()


runpod.serverless.start({"handler": handler})
