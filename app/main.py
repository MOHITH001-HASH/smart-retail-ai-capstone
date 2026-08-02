"""FastAPI service for the models created by the Colab notebook.

Copy the `artifacts/` directory downloaded from Colab into this project before
running `uvicorn app.main:app --reload`.
"""
from __future__ import annotations

import json
import os
import pickle
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import joblib
import numpy as np
import tensorflow as tf
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import ChatFeedback, ChatRequest, ChatResponse, SentimentResponse, TextRequest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DB_PATH = ROOT / "data" / "retail.db"
API_KEY = os.getenv("SMART_RETAIL_API_KEY", "change-me-in-production")
labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def require_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def clean_text(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS events (kind TEXT, label TEXT, confidence REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("CREATE TABLE IF NOT EXISTS prediction_logs (model TEXT, label TEXT, confidence REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("CREATE TABLE IF NOT EXISTS chatbot_feedback (session_id TEXT, variant TEXT, rating INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")


def log_prediction(model: str, label: str, confidence: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO events(kind,label,confidence) VALUES(?,?,?)", (model, label, float(confidence)))
        conn.execute("INSERT INTO prediction_logs(model,label,confidence) VALUES(?,?,?)", (model, label, float(confidence)))


def face_result(image: np.ndarray) -> dict:
    if app.state.face_model is None:
        raise HTTPException(status_code=503, detail="Face demo model not installed")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = app.state.haar.detectMultiScale(cv2.GaussianBlur(gray, (5, 5), 0), scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        raise HTTPException(status_code=422, detail="No face detected in the uploaded image")
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    customer_id, distance = app.state.face_model.predict(cv2.resize(gray[y:y+h, x:x+w], (94, 125)))
    recognized = distance < 70
    name = app.state.face_names.get(customer_id, "unknown") if recognized else "unknown"
    confidence = 1 - min(float(distance), 100) / 100
    log_prediction("face", name, confidence)
    return {"customer_id": name, "status": "returning_customer" if recognized else "unknown_customer", "distance": round(float(distance), 2), "face_box": [int(x), int(y), int(w), int(h)]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    required = ["product_classifier.keras", "sentiment_model.joblib", "vectorizer.joblib", "chatbot_model.joblib", "chatbot_vectorizer.joblib", "intents.json"]
    missing = [name for name in required if not (ARTIFACTS / name).exists()]
    if missing:
        raise RuntimeError(f"Missing model artifacts: {missing}. Run the Colab notebook and copy artifacts/ here.")
    app.state.product_model = tf.keras.models.load_model(ARTIFACTS / "product_classifier.keras")
    app.state.sentiment_model = joblib.load(ARTIFACTS / "sentiment_model.joblib")
    app.state.vectorizer = joblib.load(ARTIFACTS / "vectorizer.joblib")
    app.state.chatbot_model = joblib.load(ARTIFACTS / "chatbot_model.joblib")
    app.state.chatbot_vectorizer = joblib.load(ARTIFACTS / "chatbot_vectorizer.joblib")
    app.state.intents = json.loads((ARTIFACTS / "intents.json").read_text(encoding="utf-8"))
    app.state.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if app.state.haar.empty():
        raise RuntimeError("OpenCV Haar cascade unavailable")
    app.state.distilbert = None
    app.state.distilbert_tokenizer = None
    distilbert_dir = ARTIFACTS / "distilbert_sentiment"
    if distilbert_dir.exists():
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            app.state.distilbert_tokenizer = AutoTokenizer.from_pretrained(distilbert_dir)
            app.state.distilbert = AutoModelForSequenceClassification.from_pretrained(distilbert_dir)
            app.state.distilbert.eval()
        except Exception as error:
            print(f"Optional DistilBERT model was not loaded: {error}")
    face_file = ARTIFACTS / "face_lbph.yml"
    app.state.face_model = cv2.face.LBPHFaceRecognizer_create() if face_file.exists() else None
    if app.state.face_model:
        app.state.face_model.read(str(face_file))
        app.state.face_names = pickle.loads((ARTIFACTS / "face_names.pkl").read_bytes())
    init_db()
    yield


app = FastAPI(title="AI Smart Retail Platform", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


async def image_from_upload(upload: UploadFile) -> np.ndarray:
    raw = await upload.read()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="Upload a valid image file")
    return image


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify-product", dependencies=[Depends(require_api_key)])
async def classify_product(file: UploadFile = File(...)):
    image = await image_from_upload(file)
    image = cv2.cvtColor(cv2.resize(image, (28, 28)), cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
    probs = app.state.product_model.predict(image[None, ..., None], verbose=0)[0]
    idx = int(np.argmax(probs))
    result = {"category": labels[idx], "confidence": round(float(probs[idx]), 4)}
    log_prediction("product", result["category"], result["confidence"])
    return result


@app.post("/analyze-sentiment", response_model=SentimentResponse, dependencies=[Depends(require_api_key)])
def analyze_sentiment(request: TextRequest):
    if app.state.distilbert is not None:
        import torch
        inputs = app.state.distilbert_tokenizer(request.text, return_tensors="pt", truncation=True, max_length=160)
        with torch.no_grad():
            probabilities = torch.softmax(app.state.distilbert(**inputs).logits, dim=-1)[0].numpy()
        idx = int(np.argmax(probabilities))
        label = app.state.distilbert.config.id2label[idx].lower()
    else:
        x = app.state.vectorizer.transform([clean_text(request.text)])
        probabilities = app.state.sentiment_model.predict_proba(x)[0]
        idx = int(np.argmax(probabilities))
        label = str(app.state.sentiment_model.classes_[idx])
    result = SentimentResponse(label=label, confidence=round(float(probabilities[idx]), 4))
    log_prediction("sentiment", result.label, result.confidence)
    return result


@app.post("/chatbot", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
def chatbot(request: ChatRequest):
    x = app.state.chatbot_vectorizer.transform([clean_text(request.text)])
    probabilities = app.state.chatbot_model.predict_proba(x)[0]
    idx = int(np.argmax(probabilities)); confidence = float(probabilities[idx])
    intent = str(app.state.chatbot_model.classes_[idx])
    if confidence < 0.35:
        return ChatResponse(intent="fallback", response="I can help with order status, returns, shipping, store hours, and payment questions.", confidence=round(confidence, 4))
    response = next(item["responses"][0] for item in app.state.intents["intents"] if item["tag"] == intent)
    variant = request.variant or ("A" if int(uuid.uuid5(uuid.NAMESPACE_DNS, request.session_id or str(uuid.uuid4())).hex[-1], 16) % 2 == 0 else "B")
    if variant == "B":
        response = response + " Is there anything else I can help you with?"
    log_prediction("chatbot", intent, confidence)
    return ChatResponse(intent=intent, response=response, confidence=round(confidence, 4), experiment_variant=variant)


@app.post("/chatbot/feedback", dependencies=[Depends(require_api_key)])
def chatbot_feedback(feedback: ChatFeedback):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO chatbot_feedback(session_id,variant,rating) VALUES(?,?,?)", (feedback.session_id, feedback.variant, feedback.rating))
    return {"saved": True}


@app.post("/recognize-face", dependencies=[Depends(require_api_key)])
async def recognize_face(file: UploadFile = File(...)):
    return face_result(await image_from_upload(file))


@app.websocket("/ws/recognize-face")
async def recognize_face_stream(websocket: WebSocket):
    """Accept binary JPEG frames and return one recognition JSON response per frame."""
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                await websocket.send_json({"error": "Send a valid JPEG or PNG frame"})
                continue
            try:
                await websocket.send_json(face_result(image))
            except HTTPException as error:
                await websocket.send_json({"error": error.detail})
    except WebSocketDisconnect:
        return


@app.get("/dashboard/stats", dependencies=[Depends(require_api_key)])
def dashboard_stats():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT kind,label,COUNT(*) AS count FROM events GROUP BY kind,label ORDER BY kind,count DESC").fetchall()
    return {"events": [{"kind": kind, "label": label, "count": count} for kind, label, count in rows]}


@app.get("/monitoring/summary", dependencies=[Depends(require_api_key)])
def monitoring_summary():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT model, COUNT(*), AVG(confidence), SUM(CASE WHEN confidence < 0.60 THEN 1 ELSE 0 END) FROM prediction_logs GROUP BY model").fetchall()
        variants = conn.execute("SELECT variant, COUNT(*), AVG(rating) FROM chatbot_feedback GROUP BY variant").fetchall()
    return {"models": [{"model": model, "predictions": count, "average_confidence": round(avg or 0, 4), "low_confidence_predictions": low} for model, count, avg, low in rows], "chatbot_ab_test": [{"variant": variant, "ratings": count, "average_rating": round(avg or 0, 2)} for variant, count, avg in variants]}
