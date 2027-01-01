"""Hair and scalp image classifier API (runs on a Hugging Face Docker Space).

Learning project only. It does not diagnose and does not replace a doctor.
"""
import hmac
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
CLASSES = CFG["classes"]
SIZE = int(CFG.get("img_size", 224))
MEAN = np.array(CFG.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array(CFG.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
THRESHOLD = float(CFG.get("threshold", 0.6))
# photo quality gate (defaults are cautious; tune them on your own photos, see README)
MIN_SHARPNESS = float(CFG.get("min_sharpness", 8))      # variance of the Laplacian on a 256x256 grey copy
MIN_BRIGHT = float(CFG.get("min_brightness", 25))        # mean grey level, 0-255
MAX_BRIGHT = float(CFG.get("max_brightness", 235))
MAX_BYTES = 4 * 1024 * 1024        # Vercel rejects request bodies above 4.5 MB
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
API_KEY = os.environ.get("API_KEY", "")          # set as a Space secret; empty = open API

SESSION = ort.InferenceSession(str(HERE / "model.onnx"), providers=["CPUExecutionProvider"])
INPUT = SESSION.get_inputs()[0].name

NOTICE = ("For learning only. This is not a medical diagnosis and does not replace a doctor. "
          "See a dermatologist for hair loss, pain, bleeding, sores or a spreading rash.")

app = FastAPI(title="Hair and scalp classifier", version="1.0")
router = APIRouter()


def preprocess(img: Image.Image) -> np.ndarray:
    """Same steps as training: resize shorter side to 256, centre-crop, normalise."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    # same rule as torchvision Resize(256): shorter side = 256, longer side truncated
    nw, nh = (256, int(256 * h / w)) if w <= h else (int(256 * w / h), 256)
    img = img.resize((nw, nh), Image.BILINEAR)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return ((x - MEAN) / STD).astype(np.float32)


def quality_check(img: Image.Image):
    """Returns (problem or None, measurements). Catches blank, very dark, burnt-out and out-of-focus photos."""
    g = np.asarray(ImageOps.exif_transpose(img).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float64)
    c = g[1:-1, 1:-1]
    sharp = float((4 * c - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).var())
    bright = float(g.mean())
    m = {"sharpness": round(sharp, 1), "brightness": round(bright, 1)}
    if bright < MIN_BRIGHT: return "too_dark", m
    if bright > MAX_BRIGHT: return "too_bright", m
    if sharp < MIN_SHARPNESS: return "blurry_or_blank", m
    return None, m


QUALITY_TEXT = {"too_dark": "The photo is too dark. Take it in good light.",
                "too_bright": "The photo is too bright or washed out. Avoid direct glare.",
                "blurry_or_blank": "The photo is blurry or blank. Hold the phone steady and focus on the scalp or hair."}


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


@router.get("/health")
def health():
    return {"ok": True, "classes": CLASSES, "threshold": THRESHOLD}


@router.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str = Header(default="")):
    if API_KEY and not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, "Missing or wrong API key.")
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Please upload a JPG, PNG or WEBP image.")
    data = await file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 4 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not a readable image.")
    if min(img.size) < 64:
        raise HTTPException(422, "The image is too small. Use at least 64 x 64 pixels.")

    problem, qm = quality_check(img)
    if problem:                                   # do not guess on a bad photo
        return JSONResponse({"label": None, "best_guess": None, "confidence": 0.0, "unsure": True, "reason": "photo_quality",
                             "message": QUALITY_TEXT[problem], "quality": {"problem": problem, **qm}, "probabilities": {},
                             "latency_ms": 0.0, "notice": NOTICE})
    t0 = time.perf_counter()
    logits = SESSION.run(None, {INPUT: preprocess(img)})[0][0]
    probs = softmax(logits.astype(np.float64))
    order = np.argsort(-probs)
    top = int(order[0])
    conf = float(probs[top])
    is_other = CLASSES[top] == CFG.get("other_class", "other")
    unsure = conf < THRESHOLD or is_other
    reason = "not_hair_or_scalp" if is_other else ("low_confidence" if conf < THRESHOLD else None)
    messages = {"not_hair_or_scalp": "This does not look like a hair or scalp photo. Try a close, well-lit photo of the scalp or hair.",
                "low_confidence": "I am not sure about this photo. Try again in better light, or see a dermatologist if you are worried."}
    return JSONResponse({
        "label": None if unsure else CLASSES[top],
        "best_guess": CLASSES[top],
        "confidence": round(conf, 4),
        "unsure": bool(unsure),
        "reason": reason,
        "message": messages.get(reason),
        "quality": qm,
        "probabilities": {CLASSES[i]: round(float(probs[i]), 4) for i in order},
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "notice": NOTICE,
    })


# Vercel sends the request with or without the /api prefix, so serve both.
app.include_router(router)
app.include_router(router, prefix="/api")


# Vercel may pass the path as /api/index, /api/predict or /predict depending on the rewrite.
# Normalise every variant to /health or /predict so the routes always match.
@app.middleware("http")
async def normalise_path(request, call_next):
    path = request.scope.get("path", "")
    for name in ("health", "predict"):
        if path.rstrip("/").endswith("/" + name):
            request.scope["path"] = "/" + name
            break
    else:
        q = request.query_params.get("path", "")          # fallback: ?path=predict
        if q in ("health", "predict"):
            request.scope["path"] = "/" + q
    return await call_next(request)
