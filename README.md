# 💵 Fake Currency Detection System — Flask

CNN-powered counterfeit note detection with a beautiful dark-theme web UI.
No Streamlit — pure Flask + HTML + CSS + JavaScript.

---

## 📁 Project Structure

```
fake_currency_flask/
│
├── dataset/
│   ├── real/                  ← Genuine note images
│   └── fake/                  ← Counterfeit note images
│
├── model/
│   └── currency_model.h5      ← Auto-saved after training
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py          ← Image feature extraction
│   └── train_model.py         ← CNN training script
│
├── static/
│   ├── css/style.css          ← Dark theme UI styles
│   └── js/app.js              ← Frontend JavaScript
│
├── templates/
│   └── index.html             ← Main HTML page
│
├── app.py                     ← Flask backend (all routes)
├── predict.py                 ← CNN prediction module
├── generate_dummy_data.py     ← Synthetic test image generator
├── install.bat                ← Windows one-click installer
└── requirements.txt
```

---

## 🚀 Setup — Step by Step

### Step 1 — Install packages
```bash
# Windows: double-click install.bat
# OR manually:
python -m pip install flask tensorflow opencv-python pillow numpy matplotlib seaborn scikit-learn
```

### Step 2 — Add dataset
```
dataset/real/  →  genuine note images (JPG/PNG)
dataset/fake/  →  counterfeit note images (JPG/PNG)
```
No images? Generate dummy data:
```bash
python generate_dummy_data.py
```

### Step 3 — Train CNN
```bash
python -m src.train_model
```

### Step 4 — Run app
```bash
python app.py
```
Open browser → **http://localhost:5000**

---

## 🌐 Web UI Features

| Tab | Feature |
|-----|---------|
| 📁 Upload Image | Drag & drop or click to upload |
| 📸 Camera Snapshot | Browser webcam capture & detect |
| 🎥 Live Webcam | Real-time OpenCV MJPEG stream |

---

## 🔗 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET  | `/` | Main UI page |
| POST | `/predict` | Upload image → JSON result |
| POST | `/predict-camera` | Base64 image → JSON result |
| POST | `/start-camera` | Start OpenCV webcam |
| POST | `/stop-camera` | Stop webcam |
| GET  | `/camera-result` | Latest live detection result |
| GET  | `/video-feed` | MJPEG live stream |
| GET  | `/health` | Model status check |

---

## 📊 JSON Response Format

```json
{
  "success": true,
  "label": "REAL",
  "confidence": 94.23,
  "raw_score": 0.9423,
  "watermark_score": 42.1,
  "edge_density": 8.3,
  "avg_color": {"R": 178.2, "G": 162.5, "B": 108.1}
}
```
