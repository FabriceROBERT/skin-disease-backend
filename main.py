# main.py — SavedModel via TFSMLayer (Keras 3) + labels + endpoints de debug

import os, io, json
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf
import keras  # Keras 3 (pour TFSMLayer)

# === 1) Instance FastAPI ===
app = FastAPI(title="Skin Disease API", version="1.0.0")

# CORS (ajuste l'origine en prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === 2) Chemins & prétraitement ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR    = os.path.join(BASE_DIR, "app", "models", "saved_model")   # dossier SavedModel
CLASSES_PATH = os.path.join(BASE_DIR, "app", "models", "classes.json")

# ⚠️ Doivent correspondre à l'entraînement
IMG_SIZE = (224, 224)
RESCALE  = 1.0 / 255.0

print("📄 Model path:", MODEL_DIR)
print("🔄 Chargement du modèle (SavedModel via TFSMLayer)...")

# === 3) Charger SavedModel via TFSMLayer ===
#   Keras 3 ne charge plus SavedModel avec load_model() → on utilise TFSMLayer.
tfsml = keras.layers.TFSMLayer(MODEL_DIR, call_endpoint="serving_default")
inp = tf.keras.Input(shape=(*IMG_SIZE, 3), dtype=tf.float32, name="input_image")
out = tfsml(inp)

# La sortie peut être un dict / liste / tenseur → on récupère proprement le tenseur
def _first_tensor(y):
    if isinstance(y, dict):
        return _first_tensor(next(iter(y.values())))
    if isinstance(y, (list, tuple)):
        return _first_tensor(y[0])
    return y

out = _first_tensor(out)
model = tf.keras.Model(inp, out, name="skin_model_serving")
print("✅ Modèle chargé (TFSMLayer)")

# === 4) Labels (optionnel mais recommandé) ===
IDX_TO_CLASS = None
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        # convertit les clés (souvent str) en int
        IDX_TO_CLASS = {int(k): v for k, v in data.items()}
    print(f"🏷️ {len(IDX_TO_CLASS)} labels chargés depuis classes.json")
else:
    print("⚠️ classes.json introuvable : les réponses auront des indices numériques.")

# === 5) Utilitaires ===
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)               # même resize qu'à l'entraînement
    arr = np.asarray(img, dtype="float32")
    arr *= RESCALE                           # même normalisation
    return np.expand_dims(arr, axis=0)       # (1,H,W,3)

def to_probs(pred) -> np.ndarray:
    """Normalise la sortie (tensor/list/etc.) en np.array shape (C,)."""
    pred = np.array(pred)
    # prédiction attendue shape (1, C) -> on squeeze la batch dim
    if pred.ndim == 2 and pred.shape[0] == 1:
        pred = pred[0]
    return pred

def label_of(i: int):
    return IDX_TO_CLASS[i] if IDX_TO_CLASS and i in IDX_TO_CLASS else i

# === 6) Endpoints ===
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "img_size": IMG_SIZE}

@app.get("/labels")
def labels():
    if not IDX_TO_CLASS:
        return {"detail": "classes.json non chargé"}
    return IDX_TO_CLASS

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    topk: int = Query(3, ge=1, description="Nombre de meilleures classes à retourner"),
):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(400, "Format non supporté (JPG/PNG/WEBP).")

    try:
        x = preprocess_image(await file.read())
    except Exception:
        raise HTTPException(400, "Impossible de lire l'image.")

    try:
        y = model.predict(x, verbose=0)
    except Exception as e:
        raise HTTPException(500, f"Inférence impossible: {e}")

    probs = to_probs(y)  # (C,)
    n_classes = probs.shape[-1]

    # Sanity check cohérence mapping↔︎nb classes
    if IDX_TO_CLASS and len(IDX_TO_CLASS) != n_classes:
        print(f"⚠️ Mismatch labels/probas : {len(IDX_TO_CLASS)} labels vs {n_classes} classes.")

    # Tri desc
    order = np.argsort(probs)[::-1]
    topk = min(topk, n_classes)

    top_list = [
        {"label": label_of(int(i)), "score": float(probs[int(i)])}
        for i in order[:topk]
    ]
    top1 = top_list[0]

    return {
        "filename": file.filename,
        "top1": top1,
        "topk": top_list,
    }
