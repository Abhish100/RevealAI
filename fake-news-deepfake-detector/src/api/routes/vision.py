from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Dict
import os
import tempfile
from src.vision.deepfake_cnn import load_trained_model, predict_deepfake

router = APIRouter()

MODEL_PATH = os.environ.get("DEEPFAKE_MODEL_PATH", "deepfake_detection_model.h5")

try:
    model = load_trained_model(MODEL_PATH)
except Exception as e:
    model = None
    print(f"[vision] Warning: Could not load model: {e}")

@router.post("/vision/deepfake/predict", response_model=Dict[str, float])
def predict_deepfake_api(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    # Save uploaded file to a temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[-1]) as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name
    try:
        label, confidence = predict_deepfake(model, tmp_path)
    finally:
        os.remove(tmp_path)
    return {"label": label, "confidence": confidence}
