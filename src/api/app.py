import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from src.model.predict import load_trained_model, predict_image
from src.realtime.camera_stream import MultiCameraStream
from src.realtime.inference import run_inference_on_frame
from src.utils.config import MODEL_PATH, PREDICTION_LOG_PATH

app = FastAPI(title="Tyre Health Classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_trained_model(MODEL_PATH, fail_on_missing=False)


def _decode_upload_to_bgr(contents: bytes):
    nparr = np.frombuffer(contents, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded. Train and save models/tyre_model.h5 first."})

    contents = await file.read()
    frame = _decode_upload_to_bgr(contents)
    if frame is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image upload."})

    result = predict_image(model, frame)
    return {
        "status": result["status"],
        "confidence": round(result["confidence"], 4),
        "crack_score": round(result["crack_score"], 4),
        "wear_score": round(result["wear_score"], 4),
    }


def _multipart_frame_generator(camera_id: int | None = None):
    if model is None:
        return

    camera_ids = [camera_id] if camera_id is not None else [0, 1, 2, 3]
    cams = MultiCameraStream(camera_ids)
    cams.start()
    try:
        while True:
            frames = cams.read_frames()
            for cam_id, frame in frames.items():
                annotated, _ = run_inference_on_frame(model, frame, cam_id)
                ok, encoded = cv2.imencode(".jpg", annotated)
                if not ok:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
                )
    finally:
        cams.stop()


@app.get("/stream")
def stream(camera: int | None = Query(default=None)):
    return StreamingResponse(_multipart_frame_generator(camera), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/latest-status")
def latest_status():
    if not PREDICTION_LOG_PATH.exists():
        return {"cameras": {}}

    latest = defaultdict(dict)
    with PREDICTION_LOG_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cam_id = row.get("camera_id")
            if cam_id is None:
                continue
            latest[str(cam_id)] = {
                "status": row.get("status", "Unknown"),
                "confidence": float(row.get("confidence", 0.0)),
                "blur_score": float(row.get("blur_score", 0.0)),
                "crack_score": float(row.get("crack_score", 0.0)),
                "wear_score": float(row.get("wear_score", 0.0)),
                "timestamp": row.get("timestamp"),
            }
    return {"cameras": dict(latest)}
