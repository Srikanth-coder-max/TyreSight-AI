# Tyre Health Classification System

## Description
Tyre Health Classification System is an end-to-end computer vision pipeline that classifies tyre images as Good or Defective using TensorFlow and OpenCV. It is designed for real-time inspection, developer-side performance gating, and edge deployment with TFLite artifacts for in-car or embedded installation.

## Tech Stack
- Languages: Python, JavaScript
- Deep Learning: TensorFlow, Keras
- Computer Vision: OpenCV, Pillow, NumPy
- Data Science: Pandas, scikit-learn, Matplotlib
- Backend: FastAPI, Uvicorn
- Frontend: React, Vite
- Edge Deployment: TensorFlow Lite, model quantization
- DevOps: GitHub Actions

## Why This Project
Standard tyre inspection pipelines often miss defects when lighting changes, blur appears, or camera angles shift. This system uses a sequential CNN baseline plus an EfficientNetB0 transfer-learning model, then exports the best model to TFLite so it can run on car-side or embedded hardware.

## Architecture

```mermaid
flowchart LR
  A[Raw Tyre Images] --> B[EDA and Preprocessing]
  B --> C[Train Baseline CNN]
  B --> D[Train EfficientNetB0]
  C --> E[Model Evaluation]
  D --> E
  E --> F[Accuracy Gate >= 85%]
  F --> G[TFLite Export]
  G --> H[FastAPI Inference Service]
  H --> I[Real-time 4-Camera Monitoring]
  H --> J[React Dashboard]
  H --> K[Prediction Logs]
```

## Key Features
- Automated preprocessing with resizing, normalization, histogram equalization, and noise reduction.
- Real-time 4-camera monitoring with OpenCV and inference overlays.
- EfficientNetB0 fine-tuning for stronger accuracy than the baseline CNN.
- Developer performance gate that fails if test accuracy is below 85%.
- Car-installable export pipeline with dynamic, fp16, and int8 TFLite variants.
- Logging of timestamp, camera ID, confidence, blur score, crack score, and wear score.
- React dashboard for live inspection, alerts, and confidence tracking.

## Quantitative Results
Run the evaluation notebook and performance gate to generate the latest numbers from your dataset. The project is configured to target:

| Metric | Target |
|---|---:|
| Accuracy | >= 85% |
| F1-Score | >= 0.85 |
| Precision | >= 0.85 |
| Inference Latency | Low enough for edge use |

## How to Run

### Quick Start
```powershell
python -m src.model.train --model-type efficientnet --output models/tyre_model_efficientnetb0.h5
python -m src.model.performance_gate --model models/tyre_model_efficientnetb0.h5 --threshold 0.85 --model-type efficientnet
python -m src.model.export_tflite --model models/tyre_model_efficientnetb0.h5 --model-type efficientnet --output-dir models
```

### Full Setup
1. Create a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Run notebooks in order:
   - `notebooks/01_eda.ipynb`
   - `notebooks/02_preprocessing.ipynb`
   - `notebooks/03_model_training.ipynb`
   - `notebooks/04_evaluation.ipynb`
4. Start API: `uvicorn src.api.app:app --reload`
5. Start frontend: `cd frontend && npm install && npm run dev`

## Results and Validation
- Use `notebooks/04_evaluation.ipynb` to review accuracy, confusion matrix, precision, recall, and F1.
- Use `src/model/performance_gate.py` to enforce the 85% threshold before deployment.
- Use `src/model/export_tflite.py` to generate edge-ready `.tflite` models.

## Real-World Robustness
- Lighting fix: histogram equalization on luminance channel.
- Blur detection: Laplacian variance.
- Noise reduction: Gaussian blur.
- Bonus crack signal: edge-density heuristic.
- Bonus wear estimation: histogram-based heuristic.

## API Endpoints
- `POST /predict` - predict Good or Defective from an uploaded image.
- `GET /stream` - MJPEG stream for camera feeds.
- `GET /latest-status` - latest camera predictions from logs.

## Logging
Prediction history is stored in `logs/prediction_history.csv` with:
- timestamp
- camera_id
- status
- confidence
- blur_score
- crack_score
- wear_score

## Demo
Add a screenshot or GIF of the dashboard here once you run the system locally. A short live image makes the project easier to review.

## Research Note
The training pipeline was inspired by transfer-learning practice in computer vision and by the need to handle noisy real-world inspection data reliably.

## GitHub Publishing
This workspace is not yet initialized as a git repository. After you confirm the final content, I can initialize the repo locally and give you the exact commands to create a new GitHub repository and push it.
