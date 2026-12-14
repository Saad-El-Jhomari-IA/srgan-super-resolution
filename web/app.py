import base64
import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from keras.models import load_model
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "gen_N10000_e8.h5"
INDEX_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(title="SRGAN Super-Resolution API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

generator = load_model(MODEL_PATH, compile=False)


def pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/")
def serve_home():
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health_check():
    return {"status": "ok", "model": MODEL_PATH.name}


@app.post("/api/upscale")
async def upscale_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Veuillez envoyer un fichier image valide.")

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Impossible de lire l'image.") from exc

    # Préparation de l'entrée LR (32x32) attendue par le modèle
    lr_pil = pil_img.resize((32, 32), Image.Resampling.BICUBIC)
    lr_arr = np.asarray(lr_pil, dtype=np.float32) / 255.0
    lr_batch = np.expand_dims(lr_arr, axis=0)

    # Inférence SRGAN -> (1, 128, 128, 3)
    sr_batch = generator.predict(lr_batch, verbose=0)
    sr_arr = np.clip(sr_batch[0], 0.0, 1.0)
    sr_uint8 = (sr_arr * 255.0).round().astype(np.uint8)
    sr_pil = Image.fromarray(sr_uint8)

    return {
        "lr_size": [32, 32],
        "sr_size": [128, 128],
        "lr_image_b64": pil_to_base64_png(lr_pil),
        "sr_image_b64": pil_to_base64_png(sr_pil),
    }