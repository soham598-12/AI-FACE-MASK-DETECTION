# AI Mask Detection System

**Team:** 404: Mask Not Found  
**Team Members:** Dhatri, Snigdha, Shradha, Aradhya

An interactive Machine Learning & Computer Vision Streamlit web application built for live faculty demonstrations. The system detects faces in real-time webcam streams and uploaded images, classifying each face as **MASK** (green bounding box) or **NO MASK** (red bounding box) with actual confidence scores.

---

## System Workflow

```text
Camera / Image  →  Face Detection (YuNet)  →  Image Preprocessing (128×128 RGB)  →  ML Model (36 CV Features + Random Forest)  →  Prediction (MASK / NO MASK)
```

---

## Project Structure

```text
AI-Mask/
├── app.py                                 # Main 5-page Streamlit application
├── requirements.txt                       # Python package dependencies
├── .streamlit/config.toml                 # Streamlit dark theme configuration
├── dataset/
│   ├── with_mask/                         # 250 labeled masked face images
│   └── without_mask/                      # 250 labeled unmasked face images
├── models/
│   ├── face_detection_yunet_2023mar.onnx  # OpenCV YuNet face detection model
│   ├── mask_detector.pkl                  # Trained StandardScaler + RandomForest pipeline
│   └── model_metadata.json                # Evaluation metrics, confusion matrix & feature importances
└── src/
    ├── __init__.py
    ├── dataset_builder.py                 # Prototype dataset generator
    ├── features.py                        # 36-feature preprocessing & CV feature extractor
    ├── train_model.py                     # Model training & evaluation script
    ├── detector.py                        # YuNet + trained classifier inference engine
    └── ui_styles.py                       # Custom dashboard CSS & KPI card components
```

---

## Installation & Setup

1. **Create and activate a virtual environment** (a `.venv` directory is already prepared in this workspace):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   *(If running without activating `.venv` first, execute `.venv/bin/streamlit run app.py`.)*

---

## Features

- **Home:** Project introduction, objectives, live system status, workflow diagram, and session detection summary.
- **Live Detection:**
  - **Real-Time Webcam Stream (OpenCV):** Start/Stop controls, low-latency capture (`640×480`), green (`MASK`) / red (`NO MASK`) bounding boxes, live FPS, latency, and per-face confidence badges.
  - **Browser Camera Snapshot:** Fallback camera capture directly in the browser.
- **Image Detection:** Upload `JPG`, `JPEG`, or `PNG` images, run the trained ML model, view side-by-side annotated predictions, inspect per-face probability breakdowns, and download the annotated PNG.
- **About Model:** Workflow diagram, dataset breakdown, model architecture, confusion matrix, top-10 feature importances, limitations, and future improvements.
- **Project Information:** Team **404: Mask Not Found** member showcase (**Dhatri, Snigdha, Shradha, Aradhya**) and project specifications.

---

## Retraining on Custom Real-World Images (Optional)

If you want to replace the prototype dataset with your own labeled photos:
1. Put masked face images inside `dataset/with_mask/` and unmasked face images inside `dataset/without_mask/`.
2. Run:
   ```bash
   python -m src.train_model
   ```
   This updates `models/mask_detector.pkl` and `models/model_metadata.json` automatically.
