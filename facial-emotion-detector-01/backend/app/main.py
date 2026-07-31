from io import BytesIO
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from transformers import pipeline

MODEL_NAME = "dima806/facial_emotions_image_detection"
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE = 8 * 1024 * 1024  # 8 MB

app = FastAPI(title="Facial Emotion Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier: Any | None = None


def get_classifier() -> Any:
    """Load the model lazily so the server can start immediately."""
    global classifier
    if classifier is None:
        classifier = pipeline("image-classification", model=MODEL_NAME)
    return classifier


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)) -> dict[str, Any]:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error

    try:
        predictions = get_classifier()(image, top_k=7)
    except Exception as error:
        raise HTTPException(status_code=503, detail="The prediction model is unavailable. Try again shortly.") from error

    emotions = [
        {"label": item["label"].replace("_", " ").title(), "score": round(item["score"] * 100, 2)}
        for item in predictions
    ]
    return {"emotion": emotions[0], "predictions": emotions}
