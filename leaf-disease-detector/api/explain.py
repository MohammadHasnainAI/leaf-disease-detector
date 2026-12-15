"""POST /api/explain

Body (JSON): {"label": "<class name from class_names.json>", "confidence": 93.2}

Explains a result that the model has already produced. It does not classify
the image and does not give treatment, spray or fertilizer advice.
Requires the DEEPSEEK_API_KEY environment variable.
"""
import json
import os
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(BASE_DIR, "model", "class_names.json")

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
MAX_BODY_BYTES = 4096

SYSTEM_PROMPT = (
    "You explain the result of a leaf image classifier to a non-expert in simple, plain English. "
    "You receive the plant name, the condition the classifier found, and how confident the classifier was. "
    "Rules you must follow:\n"
    "1. Explain only the result you were given. Do not predict, guess or mention any other plant or disease.\n"
    "2. Do not give treatment, spray, fungicide, pesticide, fertilizer or home remedy advice, "
    "and do not tell the user what to do to the plant.\n"
    "3. Explain what the condition name means in everyday words, if it is a condition.\n"
    "4. Explain that the confidence percentage shows how sure the model is about its own guess. "
    "It is not a medical or agricultural diagnosis.\n"
    "5. If the result is healthy, say the model sees no sign of disease on this leaf.\n"
    "6. If the confidence is below 50 percent, say the model is not very sure and a clearer photo of one leaf may help.\n"
    "7. Write 3 to 5 short sentences. Use a friendly, calm tone. Do not use headings, bullet points or bold text."
)

_labels = None


def load_labels():
    global _labels
    if _labels is None:
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if all(isinstance(v, int) for v in raw.values()):
                raw = sorted(raw, key=raw.get)
            else:
                raw = [raw[k] for k in sorted(raw, key=int)]
        _labels = list(raw)
    return _labels


def describe(label):
    plant, sep, status = label.partition("___")
    if not sep:
        plant, status = "", label

    def clean(text):
        return text.replace("_", " ").strip().title()

    return clean(plant), clean(status)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
        self._json(405, {"error": "Send the result with POST."})

    def do_POST(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            return self._json(500, {"error": "The explanation service is not set up yet."})

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            return self._json(400, {"error": "The request is invalid. Analyze a leaf image first."})

        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "The request is invalid. Analyze a leaf image first."})
        if not isinstance(data, dict):
            return self._json(400, {"error": "The request is invalid. Analyze a leaf image first."})

        try:
            labels = load_labels()
        except Exception:
            traceback.print_exc()
            return self._json(500, {"error": "The class labels could not be loaded on the server."})

        label = data.get("label")
        confidence = data.get("confidence")
        if label not in labels or not is_number(confidence) or not 0 <= confidence <= 100:
            return self._json(400, {"error": "This result is not recognized. Analyze a leaf image first."})

        plant, status = describe(label)
        user_message = (
            f"Plant: {plant}\n"
            f"Condition found: {status}\n"
            f"Classifier confidence: {confidence:.1f} percent"
        )

        payload = json.dumps({
            "model": DEEPSEEK_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": 250,
            "temperature": 0.3,
            "stream": False,
        }).encode("utf-8")

        req = urllib.request.Request(
            DEEPSEEK_URL,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            text = result["choices"][0]["message"]["content"].strip()
        except Exception:
            traceback.print_exc()
            return self._json(502, {"error": "No explanation is available right now. Please try again in a moment."})

        if not text:
            return self._json(502, {"error": "No explanation is available right now. Please try again in a moment."})

        return self._json(200, {"explanation": text})
