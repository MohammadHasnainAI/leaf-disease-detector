"""POST /api/predict

Accepts multipart/form-data with a single field named "file" holding a leaf
image, runs the MobileNetV2 ONNX model and returns the top prediction.
"""
import io
import json
import os
import traceback
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "leaf_model.onnx")
LABELS_PATH = os.path.join(BASE_DIR, "model", "class_names.json")

IMG_SIZE = 224
# "tf" scales pixels to [-1, 1], which matches Keras MobileNetV2 preprocess_input.
# Switch to "imagenet" if the model was trained with ImageNet mean/std normalization.
NORMALIZE = "tf"

MAX_BYTES = 4 * 1024 * 1024
MIN_SIDE_PX = 32
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
LOW_CONFIDENCE_PCT = 50.0

_session = None
_labels = None


def load_model():
    global _session, _labels
    if _session is None:
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    if _labels is None:
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if all(isinstance(v, int) for v in raw.values()):
                raw = sorted(raw, key=raw.get)  # {"Apple___healthy": 0, ...}
            else:
                raw = [raw[k] for k in sorted(raw, key=int)]  # {"0": "Apple___healthy", ...}
        _labels = list(raw)
    return _session, _labels


def describe(label):
    """Turn 'Tomato___Early_blight' into ('Tomato', 'Early Blight')."""
    plant, sep, status = label.partition("___")
    if not sep:
        plant, status = "", label

    def clean(text):
        return text.replace("_", " ").strip().title()

    return clean(plant), clean(status)


def preprocess(img, input_shape):
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    if NORMALIZE == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
    else:
        x = x * 2.0 - 1.0
    x = x[np.newaxis, ...]  # NHWC
    if len(input_shape) == 4 and input_shape[1] == 3:  # model expects NCHW
        x = np.transpose(x, (0, 3, 1, 2))
    return np.ascontiguousarray(x, dtype=np.float32)


def to_probabilities(output):
    x = np.asarray(output, dtype=np.float64).reshape(-1)
    # If the model already ends in softmax, the values sum to 1 and lie in [0, 1].
    if x.min() >= 0 and x.max() <= 1 and abs(x.sum() - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def extract_file(content_type, body):
    head = b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n"
    msg = BytesParser(policy=default).parsebytes(head + body)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            return part.get_payload(decode=True)
    return None


def open_image(raw):
    probe = Image.open(io.BytesIO(raw))
    fmt = probe.format
    probe.verify()  # checks file integrity; the image must be reopened afterwards
    img = Image.open(io.BytesIO(raw))
    img.load()
    return fmt, img


class handler(BaseHTTPRequestHandler):
    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json(405, {"error": "Upload a leaf image with POST."})

    def do_POST(self):
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            return self._json(400, {"error": "Upload the image as form data."})

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return self._json(400, {"error": "No file received. Choose a leaf image and try again."})
        if length > MAX_BYTES + 256 * 1024:  # allow room for multipart headers
            return self._json(413, {"error": "This image is larger than 4 MB. Choose a smaller photo."})

        body = self.rfile.read(length)
        try:
            raw = extract_file(ctype, body)
        except Exception:
            raw = None
        if not raw:
            return self._json(400, {"error": "No file received. Choose a leaf image and try again."})
        if len(raw) > MAX_BYTES:
            return self._json(413, {"error": "This image is larger than 4 MB. Choose a smaller photo."})

        try:
            fmt, img = open_image(raw)
        except Exception:
            return self._json(400, {"error": "This file is not a valid image. Please upload a JPG, PNG or WEBP photo."})

        if fmt not in ALLOWED_FORMATS:
            return self._json(400, {"error": "This image type is not supported. Please upload a JPG, PNG or WEBP photo."})

        img = ImageOps.exif_transpose(img).convert("RGB")
        if min(img.size) < MIN_SIDE_PX:
            return self._json(400, {"error": "This image is too small to analyze. Please upload a clearer photo."})

        try:
            session, labels = load_model()
            model_input = session.get_inputs()[0]
            logits = session.run(None, {model_input.name: preprocess(img, model_input.shape)})[0]
            probs = to_probabilities(logits)
        except Exception:
            traceback.print_exc()
            return self._json(500, {"error": "The model could not process this image. Please try again."})

        if len(probs) != len(labels):
            print(f"Model outputs {len(probs)} classes but {len(labels)} labels were loaded.")
            return self._json(500, {"error": "The model and its labels do not match on the server."})

        order = np.argsort(probs)[::-1][:3]
        top = []
        for idx in order:
            label = labels[int(idx)]
            plant, status = describe(label)
            top.append({
                "label": label,
                "plant": plant,
                "status": status,
                "confidence": round(float(probs[idx]) * 100, 2),
            })

        best = top[0]
        return self._json(200, {
            **best,
            "is_healthy": best["status"].lower() == "healthy",
            "low_confidence": best["confidence"] < LOW_CONFIDENCE_PCT,
            "top": top,
        })
