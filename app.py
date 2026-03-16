"""
app.py
------
Flask backend for Fake Currency Detection System.

Routes:
    GET  /              → Home page
    POST /predict       → Upload image & get prediction (JSON)
    POST /predict-camera→ Base64 camera frame & get prediction (JSON)
    GET  /video-feed    → OpenCV MJPEG live camera stream
    GET  /live          → Live camera page
    GET  /health        → Health check JSON

Run:
    python app.py
Then open: http://localhost:5000
"""

import os
import sys
import io
import base64
import time
import threading
import cv2
import numpy as np
from PIL import Image
from flask import (
    Flask, render_template, request,
    jsonify, Response, send_from_directory
)
from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB max upload
app.config['UPLOAD_FOLDER']      = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'webp'}

# ── Global camera state ────────────────────────────────────────────────────────
camera_lock   = threading.Lock()
camera_cap    = None
camera_active = False
last_frame    = None
last_result   = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


# ── Prediction helper ──────────────────────────────────────────────────────────
def run_predict(pil_img):
    """Run CNN prediction. Returns result dict or raises."""
    from predict import predict
    return predict(pil_img)


# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    model_ready = os.path.exists(
        os.path.join(os.path.dirname(__file__), 'model', 'currency_model.h5')
    )
    return render_template('index.html', model_ready=model_ready)


@app.route('/health')
def health():
    model_ready = os.path.exists(
        os.path.join(os.path.dirname(__file__), 'model', 'currency_model.h5')
    )
    return jsonify({'status': 'ok', 'model_ready': model_ready})


# ── Upload predict ─────────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict_upload():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file sent'}), 400

    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use JPG/PNG'}), 400

    try:
        pil_img = Image.open(file.stream)
        result  = run_predict(pil_img)
        return jsonify({'success': True, **result})
    except FileNotFoundError as e:
        return jsonify({'error': str(e), 'needs_training': True}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Camera snapshot predict ────────────────────────────────────────────────────
@app.route('/predict-camera', methods=['POST'])
def predict_camera():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data'}), 400

    try:
        # Strip data URL header if present
        img_data = data['image']
        if ',' in img_data:
            img_data = img_data.split(',')[1]

        raw     = base64.b64decode(img_data)
        pil_img = Image.open(io.BytesIO(raw))
        result  = run_predict(pil_img)
        return jsonify({'success': True, **result})
    except FileNotFoundError as e:
        return jsonify({'error': str(e), 'needs_training': True}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── OpenCV live camera ─────────────────────────────────────────────────────────
def camera_thread_fn(cam_index=0):
    global camera_cap, camera_active, last_frame, last_result

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        camera_active = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_analysis = 0.0

    while camera_active:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        h, w  = frame.shape[:2]
        px, py = int(w * 0.08), int(h * 0.08)

        # Guide rectangle
        cv2.rectangle(frame, (px, py), (w-px, h-py), (0, 220, 80), 2)
        cv2.putText(frame, "Place note inside box",
                    (px+5, py-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,80), 1)

        # CNN every 1.5 seconds
        now = time.time()
        if now - last_analysis >= 1.5:
            last_analysis = now
            try:
                roi     = frame[py:h-py, px:w-px]
                pil_roi = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                from predict import predict as cnn_predict
                last_result = cnn_predict(pil_roi)
            except Exception:
                pass

        # Overlay result
        if last_result:
            lbl   = last_result['label']
            conf  = last_result['confidence']
            color = (40, 200, 80) if lbl == 'REAL' else (60, 60, 220)
            text  = f"{'GENUINE' if lbl == 'REAL' else 'FAKE'}  {conf:.1f}%"
            cv2.rectangle(frame, (px, h-py-38), (w-px, h-py), color, -1)
            cv2.putText(frame, text, (px+10, h-py-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

        with camera_lock:
            last_frame = frame.copy()

        time.sleep(0.033)   # ~30 fps

    cap.release()
    with camera_lock:
        last_frame = None


@app.route('/start-camera', methods=['POST'])
def start_camera():
    global camera_active
    if camera_active:
        return jsonify({'status': 'already_running'})
    cam_index = int(request.get_json().get('cam_index', 0))
    camera_active = True
    t = threading.Thread(target=camera_thread_fn, args=(cam_index,), daemon=True)
    t.start()
    return jsonify({'status': 'started'})


@app.route('/stop-camera', methods=['POST'])
def stop_camera():
    global camera_active, last_result
    camera_active = False
    last_result   = None
    return jsonify({'status': 'stopped'})


@app.route('/camera-result')
def camera_result():
    """Poll endpoint — returns latest CNN result from live camera."""
    if last_result:
        return jsonify({'success': True, **last_result})
    return jsonify({'success': False, 'message': 'No result yet'})


def generate_frames():
    while True:
        with camera_lock:
            frame = last_frame

        if frame is None:
            time.sleep(0.05)
            continue

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.033)


@app.route('/video-feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n🚀 Fake Currency Detection System")
    print("━" * 40)
    model_path = os.path.join(os.path.dirname(__file__), 'model', 'currency_model.h5')
    if os.path.exists(model_path):
        print("✅ Model found — ready to detect!")
    else:
        print("⚠️  Model NOT found.")
        print("   Run: python -m src.train_model")
    print("━" * 40)
    print("🌐 Open: http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
