"""
ATS System — Flask REST API
Connects the Python ML backend to the web frontend.

Install: pip install flask flask-cors
Run:     python app.py
"""

import json
from dataclasses import asdict
from flask import Flask, request, jsonify
from flask_cors import CORS

from ats_pipeline import screen_resume, rank_candidates
from evaluation import evaluate, run_threshold_sweep

app = Flask(__name__)
CORS(app)  # allow requests from the frontend


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ATS Resume Screener"})


@app.route("/screen", methods=["POST"])
def screen():
    """
    Screen a single resume against a job description.

    Request JSON:
    {
        "resume": "...",
        "jd": "...",
        "name": "Candidate Name"    (optional)
    }

    Response JSON:
    {
        "score": 78,
        "verdict": "Selected",
        "cosine_sim": 0.412,
        "keyword_coverage": 0.75,
        "matched_keywords": [...],
        "missing_keywords": [...],
        "explanation": "..."
    }
    """
    data = request.get_json()
    if not data or "resume" not in data or "jd" not in data:
        return jsonify({"error": "Provide 'resume' and 'jd' fields"}), 400

    result = screen_resume(
        resume_text=data["resume"],
        jd_text=data["jd"],
        candidate_name=data.get("name", "Candidate"),
    )
    return jsonify(asdict(result))


@app.route("/rank", methods=["POST"])
def rank():
    """
    Rank multiple candidates against a job description.

    Request JSON:
    {
        "jd": "...",
        "candidates": [
            {"name": "Alice", "resume": "..."},
            {"name": "Bob",   "resume": "..."}
        ]
    }

    Response JSON:
    {
        "ranked": [ { ...ScreeningResult... }, ... ]  // sorted by score desc
    }
    """
    data = request.get_json()
    if not data or "jd" not in data or "candidates" not in data:
        return jsonify({"error": "Provide 'jd' and 'candidates' fields"}), 400

    results = rank_candidates(data["candidates"], data["jd"])
    return jsonify({"ranked": [asdict(r) for r in results]})


@app.route("/screen/pdf", methods=["POST"])
def screen_pdf():
    """
    Screen a PDF resume uploaded as a file.
    Form data: resume (file), jd (text), name (optional text)
    """
    try:
        from pdf_parser import extract_text_from_pdf
        import tempfile, os
    except ImportError:
        return jsonify({"error": "pdfplumber not installed. Run: pip install pdfplumber"}), 500

    if "resume" not in request.files:
        return jsonify({"error": "Upload a PDF file under the key 'resume'"}), 400

    jd_text = request.form.get("jd", "")
    if not jd_text:
        return jsonify({"error": "Provide 'jd' as form field"}), 400

    file = request.files["resume"]
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        resume_text = extract_text_from_pdf(tmp_path)
    finally:
        os.unlink(tmp_path)

    if not resume_text.strip():
        return jsonify({"error": "No text could be extracted from this PDF"}), 422

    result = screen_resume(
        resume_text=resume_text,
        jd_text=jd_text,
        candidate_name=request.form.get("name", file.filename),
    )
    return jsonify(asdict(result))


@app.route("/evaluate", methods=["GET"])
def run_evaluation():
    """
    Run evaluation on the built-in labeled dataset.
    Query param: threshold (int, default 65)
    """
    threshold = int(request.args.get("threshold", 65))
    metrics = evaluate(threshold_select=threshold)
    return jsonify(asdict(metrics))


@app.route("/evaluate/sweep", methods=["GET"])
def sweep():
    """
    Run threshold sweep and return metrics for each threshold.
    """
    results = run_threshold_sweep()
    return jsonify({"sweep": [asdict(m) for m in results]})


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting ATS Resume Screener API...")
    print("Endpoints:")
    print("  GET  /health")
    print("  POST /screen        — single resume (JSON)")
    print("  POST /rank          — multiple candidates (JSON)")
    print("  POST /screen/pdf    — PDF upload (multipart)")
    print("  GET  /evaluate      — run evaluation metrics")
    print("  GET  /evaluate/sweep — threshold sweep")
    app.run(debug=True, port=5000)
