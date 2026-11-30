"""WhatsApp screenshot forensics & OCR text extraction module."""
import io
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    HAS_PYTESSERACT = False


def analyze_whatsapp_image(
    image_source: Union[str, Path, bytes],
    ocr_text_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspects WhatsApp UI visual signatures, preprocesses image, and extracts OCR text."""
    if isinstance(image_source, (str, Path)):
        pil_img = Image.open(image_source).convert("RGB")
        filename = Path(image_source).name
    else:
        pil_img = Image.open(io.BytesIO(image_source)).convert("RGB")
        filename = "uploaded_whatsapp_image.png"

    width, height = pil_img.size
    rgb = np.array(pil_img)

    # Color-signature forensics for WhatsApp Light/Dark theme & red alert banners
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    total_px = max(1, rgb.shape[0] * rgb.shape[1])

    wa_light = ((r > 220) & (r < 245) & (g > 215) & (g < 240) & (b > 205) & (b < 230)) | (
        (r > 205) & (r < 230) & (g > 235) & (b > 185) & (b < 215)
    )
    wa_header = (r < 30) & (g > 75) & (g < 115) & (b > 65) & (b < 105)
    red_alert = (r > 175) & (g < 60) & (b < 60)

    wa_light_pct = round(float(np.sum(wa_light)) / total_px * 100.0, 2)
    wa_header_pct = round(float(np.sum(wa_header)) / total_px * 100.0, 2)
    red_alert_pct = round(float(np.sum(red_alert)) / total_px * 100.0, 2)
    is_whatsapp_ui = (wa_light_pct > 10.0) or (wa_header_pct > 2.5)

    # OpenCV preprocessing for OCR (grayscale + denoise + adaptive threshold)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )

    extracted_text = ""
    ocr_engine = "override"
    if ocr_text_override:
        extracted_text = ocr_text_override.strip()
    elif HAS_PYTESSERACT:
        try:
            extracted_text = pytesseract.image_to_string(thresh).strip()
            ocr_engine = "pytesseract"
        except Exception as exc:
            ocr_engine = f"pytesseract_unavailable ({type(exc).__name__})"
    else:
        ocr_engine = "pytesseract_not_installed"

    forensics_score = 55.0
    notes = []
    if is_whatsapp_ui:
        notes.append(f"WhatsApp UI signature matched (bg={wa_light_pct}%, header={wa_header_pct}%)")
    if red_alert_pct >= 2.5:
        forensics_score -= 14.0
        notes.append(f"High-alert red banner/text density ({red_alert_pct}%)")
    if "forwarded many times" in extracted_text.lower():
        forensics_score -= 26.0
        notes.append("WhatsApp 'Forwarded many times' viral chain tag detected")
    if any(k in extracted_text.lower() for k in ("pib fact check", "official advisory", "pib.gov.in")):
        forensics_score += 25.0
        notes.append("Official advisory/fact-check header identified")

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "is_whatsapp_ui": is_whatsapp_ui,
        "wa_light_pct": wa_light_pct,
        "wa_header_pct": wa_header_pct,
        "red_alert_pct": red_alert_pct,
        "ocr_engine": ocr_engine,
        "extracted_text": extracted_text,
        "image_forensics_score": max(8.0, min(95.0, forensics_score)),
        "notes": notes,
    }
