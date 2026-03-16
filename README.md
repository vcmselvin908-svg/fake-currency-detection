# 💵 Fake Currency Detection System

> CNN-powered counterfeit banknote detection using MobileNetV2 Transfer Learning + Flask

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.3-black?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📸 Screenshots

| Feature | Description |
|---|---|
| 📁 Upload Detection | Drag & drop note image → instant CNN result |
| 📸 Camera Snapshot | Browser webcam capture → one-click detect |
| 🎥 Live Webcam | Real-time OpenCV stream → auto-detect every 1.5s |

---

## ✨ Features

- ✅ **3 Detection Modes** — Upload / Camera Snapshot / Live Webcam
- ✅ **MobileNetV2 Transfer Learning** — 90%+ accuracy
- ✅ **Real-time Detection** — OpenCV MJPEG live camera stream
- ✅ **Feature Analysis** — Watermark score, Edge density, Color channels
- ✅ **Dark Theme UI** — Pure Flask + HTML + CSS + JS (No Streamlit)
- ✅ **REST API** — JSON responses for all predictions

---

## 🧠 Model Architecture

```
Input (224 × 224 × 3)
        ↓
MobileNetV2 (pretrained on ImageNet)
        ↓
GlobalAveragePooling2D
        ↓
Dense(256) → BatchNorm → Dropout(0.4)
        ↓
Dense(128) → Dropout(0.3)
        ↓
Dense(1, sigmoid)
        ↓
   REAL ✅  or  FAKE ❌
```

**2-Phase Training:**
- **Phase 1** — Train classification head only (15 epochs, lr=1e-3)
- **Phase 2** — Fine-tune MobileNetV2 top 30 layers (15 epochs, lr=1e-5)

---

## 📁 Project Structure

```
fake_currency_flask/
│
├── dataset/
│   ├── real/                  ← Genuine note images (add your own)
│   └── fake/                  ← Counterfeit note images (add your own)
│
├── model/
│   └── currency_model.h5      ← Auto-saved after training
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py          ← Image preprocessing & feature extraction
│   └── train_model.py         ← MobileNetV2 training script
│
├── static/
│   ├── css/style.css          ← Dark theme CSS
│   └── js/app.js              ← Frontend JavaScript
│
├── templates/
│   └── index.html             ← Main HTML page (3 tabs)
│
├── app.py                     ← Flask backend (all routes)
├── predict.py                 ← CNN prediction module
├── generate_dummy_data.py     ← Synthetic dataset generator
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### Step 1 — Clone the repo
```bash
git clone https://github.com/vcmselvin908-svg/fake-currency-detection.git
cd fake-currency-detection
```

### Step 2 — Install dependencies
```bash
py -3.11 -m pip install -r requirements.txt
```

### Step 3 — Add dataset
Place your currency note images in:
```
dataset/real/   →  genuine notes (JPG/PNG)
dataset/fake/   →  counterfeit notes (JPG/PNG)
```
No images? Generate synthetic test data:
```bash
py -3.11 generate_dummy_data.py
```

### Step 4 — Train the model
```bash
py -3.11 -m src.train_model
```

### Step 5 — Run the app
```bash
py -3.11 app.py
```
Open browser → **http://localhost:5000**

---

## 🔗 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET  | `/` | Main web UI |
| POST | `/predict` | Upload image → JSON result |
| POST | `/predict-camera` | Base64 image → JSON result |
| POST | `/start-camera` | Start OpenCV webcam |
| POST | `/stop-camera` | Stop webcam |
| GET  | `/camera-result` | Latest live detection result |
| GET  | `/video-feed` | MJPEG live stream |
| GET  | `/health` | Model status check |

### Sample JSON Response
```json
{
  "success": true,
  "label": "FAKE",
  "confidence": 96.42,
  "raw_score": 0.0358,
  "watermark_score": 4.2,
  "edge_density": 12.8,
  "avg_color": {
    "R": 142.3,
    "G": 139.8,
    "B": 121.4
  }
}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11, Flask 2.3 |
| ML Model | TensorFlow 2.x, MobileNetV2 |
| Image Processing | OpenCV, Pillow, NumPy |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Camera | OpenCV MJPEG stream + WebRTC |

---

## 📊 Security Features Detected

| Feature | Method |
|---------|--------|
| Watermark | Mid-tone pixel density analysis |
| Edge sharpness | Canny edge detection |
| Color accuracy | RGB channel mean analysis |
| Print quality | Noise level estimation |
| Security thread | Vertical line detection |

---

## 📝 Dataset

This project uses a real Indian currency dataset with augmentation:
- **REAL 500 AUGMENTED** — 500 genuine note images
- **FAKE 500 AUGMENTED** — 500 counterfeit note images

> Dataset not included in repo due to size. Add your own images to `dataset/real/` and `dataset/fake/`.

---

## 👨‍💻 Author

**Selvin** — [@vcmselvin908-svg](https://github.com/vcmselvin908-svg)

---

## 📄 License

This project is licensed under the MIT License.

---

⭐ **Star this repo if you found it useful!**
