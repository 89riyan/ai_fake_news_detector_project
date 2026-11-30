"""Flask Web Server for VeriFact AI — AI-Based Fake News Detector."""
import os
from flask import Flask, jsonify, render_template, request

from pipeline import FakeNewsDetectorPipeline

app = Flask(__name__)
pipeline = FakeNewsDetectorPipeline(live_network=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "ml_backend": pipeline.classifier.backend,
        "supported_inputs": ["text", "url", "whatsapp_image"],
    })


@app.route("/api/analyze/text", methods=["POST"])
def api_analyze_text():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing required 'text' field"}), 400
    return jsonify(pipeline.analyze_text(text))


@app.route("/api/analyze/url", methods=["POST"])
def api_analyze_url():
    payload = request.get_json(silent=True) or {}
    url = (payload.get("url") or "").strip()
    claim = (payload.get("claim") or "").strip()
    if not url:
        return jsonify({"error": "Missing required 'url' field"}), 400
    try:
        return jsonify(pipeline.analyze_url(url, extra_claim=claim))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/analyze/image", methods=["POST"])
def api_analyze_image():
    if "image" not in request.files:
        return jsonify({"error": "Missing required 'image' file upload"}), 400
    file_bytes = request.files["image"].read()
    ocr_override = request.form.get("ocr_text") or None
    return jsonify(pipeline.analyze_image(file_bytes, ocr_text_override=ocr_override))


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
