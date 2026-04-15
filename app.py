"""
Flask web server for AI-Generated Image Detection.
Exposes a single-page upload UI and a /detect JSON endpoint.

Usage:
    pip install flask openai pydantic python-dotenv opencv-python-headless numpy Pillow
    python app.py
    # Then open http://localhost:5000
"""

import asyncio
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from detector import detect_ai_image

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "gif", "bmp", "tiff"}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    """
    POST /detect
    Body: multipart/form-data with field 'image'
    Response: JSON with is_ai_generated, confidence, signals, and plain-English summary
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not _allowed(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, WEBP, etc."}), 400

    # Save to a temp file so OpenCV and Pillow can read it
    suffix = Path(file.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = asyncio.run(detect_ai_image(tmp_path))
    except Exception as exc:
        return jsonify({"error": f"Detection failed: {exc}"}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    # Build a human-friendly badge label for each geometric cue
    cues = result.vlm_analysis.geometric_cues

    def cue_label(value) -> str:
        if value is True:
            return "ok"
        if value is False:
            return "issue"
        return "n/a"

    return jsonify({
        "is_ai_generated": result.is_ai_generated,
        "confidence": round(result.confidence * 100, 1),
        "reasoning_summary": result.reasoning_summary,
        # Individual signals for the detail panel
        "signals": {
            "metadata": {
                "label": "Camera EXIF",
                "score": round(result.metadata_signals.exif_score * 100, 1),
                "detail": (
                    "No camera metadata found — typical of AI images."
                    if result.metadata_signals.exif_score > 0.7
                    else "Camera metadata present — consistent with a real photo."
                ),
            },
            "frequency": {
                "label": "Frequency Spectrum",
                "score": round(result.frequency_signals.grid_artifact_score * 100, 1),
                "detail": (
                    "Unusual periodic patterns in frequency domain — may indicate GAN generation."
                    if result.frequency_signals.grid_artifact_score > 0.6
                    else "Frequency spectrum looks natural."
                ),
            },
            "geometry": {
                "label": "Line Geometry",
                "score": round(result.geometry_signals.line_score * 100, 1),
                "detail": (
                    f"Detected {result.geometry_signals.line_count} line segments; "
                    f"angle distribution entropy: {result.geometry_signals.angle_entropy:.2f}."
                ),
            },
        },
        # Three geometric cues from the paper
        "geometric_cues": {
            "perspective": cue_label(cues.perspective_consistent),
            "lines":       cue_label(cues.lines_straight),
            "shadows":     cue_label(cues.shadows_consistent),
        },
        "clip_score": (
            round(result.clip_score * 100, 1) if result.clip_score is not None else None
        ),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
