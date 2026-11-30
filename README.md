# VeriFact AI — AI-Based Fake News Detector

A multi-modal Fake News Detection, Debugging, and Reliable-Source Verification project that accepts **Text**, **News URLs**, and **WhatsApp Images/Screenshots**, thoroughly analyzes and debugs each claim across 4 pipeline stages, cross-verifies against reliable websites, and outputs a final **REAL** or **FAKE** verdict.

## Architecture (4-Stage Verification Pipeline)
1. **Ingestion & Extraction (`core/url_analyzer.py`, `core/image_ocr.py`)**
   - **Text**: Normalizes headlines, articles, or WhatsApp forwards.
   - **URLs**: Parses domain trust tier, HTTPS status, spoofing/shortener patterns, and scrapes article text via `BeautifulSoup4`.
   - **WhatsApp Images**: Detects WhatsApp UI color signatures & red-alert banners using OpenCV/Pillow and extracts text via `pytesseract` OCR.
2. **NLP & Ensemble ML Classification (`core/model.py`)**
   - TF-IDF vectorization + Logistic Regression + Random Forest ensemble (`scikit-learn`, with automatic pure-NumPy fallback) combined with stylometric & WhatsApp chain-forward forensics.
3. **Reliable-Website Cross-Verification (`core/verifier.py`)**
   - Queries Wikipedia REST API, optional Google Fact Check Tools API (`GOOGLE_FACT_CHECK_API_KEY`), and trusted outlet checks across **Reuters, Associated Press, BBC News, The Hindu, PIB Fact Check, Alt News, and Snopes**.
4. **Debug Trace & Final Verdict (`core/debugger.py`, `core/pipeline.py`)**
   - Logs every stage, weight, and timing in a structured JSON debug trace before issuing the final **REAL** or **FAKE** verdict with confidence score.

## Quick Start
```bash
pip install -r requirements.txt
# Optional: install Tesseract OCR binary for WhatsApp image OCR (e.g., apt install tesseract-ocr / brew install tesseract)
python tests/test_pipeline.py
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## API Endpoints
- `GET /api/health` — Service & ML backend status
- `POST /api/analyze/text` — JSON `{"text": "..."}`
- `POST /api/analyze/url` — JSON `{"url": "https://...", "claim": "..."}`
- `POST /api/analyze/image` — Multipart form-data with `image` file
