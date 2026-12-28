
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import fitz
import pytesseract
from PIL import Image, ImageOps, ImageEnhance

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

FIELD_PATTERNS = {
    "invoice_number": [
        r"(?:invoice|bill)\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\/\-]+)",
        r"(?:tax\s+)?invoice\s*[:\-]?\s*([A-Z0-9\/\-]{4,})",
    ],
    "vehicle_number": [
        r"\b([A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4})\b",
    ],
    "policy_number": [
        r"(?:policy)\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\/\-]+)",
    ],
    "invoice_date": [
        r"(?:invoice\s+date|date)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})",
        r"(?:invoice\s+date|date)\s*[:\-]?\s*(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})",
    ],
    "total_amount": [
        r"(?:grand\s+total|total\s+amount|amount\s+due|net\s+amount|total)\s*[:\-]?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d{1,2})?)",
    ],
    "garage_name": [
        r"(?:garage|workshop|service\s+center|service\s+centre)\s*[:\-]?\s*([A-Za-z0-9 &.,'-]{3,})",
    ],
}

DOCUMENT_HINTS = {
    "repair_invoice": ["invoice", "bill to", "grand total", "amount due", "garage"],
    "policy_document": ["insurance policy", "policy number", "policy period", "insured"],
    "claim_form": ["claim form", "claimant", "date of loss", "claim number"],
    "accident_report": ["accident", "police", "fir", "incident", "date of occurrence"],
}

def _normalize_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text or "").strip()

def identify_document_type(text: str) -> str:
    lower = text.lower()
    scores = {
        kind: sum(1 for hint in hints if hint in lower)
        for kind, hints in DOCUMENT_HINTS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unknown"

def _preprocess_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("L")
    image = ImageEnhance.Contrast(image).enhance(1.7)
    return image

def extract_text_from_file(file_path: str | Path, tesseract_cmd: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    page_results: list[dict[str, Any]] = []
    if path.suffix.lower() == ".pdf":
        pdf = fitz.open(path)
        for index, page in enumerate(pdf, start=1):
            text = _normalize_text(page.get_text("text"))
            extraction_method = "pdf_text"
            if len(text) < 25:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text = _normalize_text(pytesseract.image_to_string(_preprocess_image(image)))
                extraction_method = "ocr"
            page_results.append({
                "page": index,
                "text": text,
                "extraction_method": extraction_method,
            })
        pdf.close()
    else:
        image = Image.open(path)
        text = _normalize_text(pytesseract.image_to_string(_preprocess_image(image)))
        page_results.append({
            "page": 1,
            "text": text,
            "extraction_method": "ocr",
        })

    combined = "\n".join(p["text"] for p in page_results)
    return combined, page_results

def _find_first(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,:;-")
    return None

def extract_fields(text: str) -> tuple[dict[str, Any], dict[str, float]]:
    fields: dict[str, Any] = {}
    confidence: dict[str, float] = {}
    for field, patterns in FIELD_PATTERNS.items():
        value = _find_first(patterns, text)
        if field == "vehicle_number" and value:
            value = re.sub(r"\s+", "", value).upper()
        if field == "total_amount" and value:
            try:
                value = float(value.replace(",", ""))
            except ValueError:
                pass
        fields[field] = value
        # This is a heuristic extraction indicator, not a calibrated OCR probability.
        confidence[field] = 0.85 if value else 0.0
    return fields, confidence

def process_document(file_path: str | Path, document_id: str | None = None,
                     tesseract_cmd: str | None = None) -> dict[str, Any]:
    path = Path(file_path)
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text, pages = extract_text_from_file(path, tesseract_cmd=tesseract_cmd)
    fields, confidence = extract_fields(text)
    doc_type = identify_document_type(text)
    source_references = []
    for field, value in fields.items():
        if value is None:
            continue
        for page in pages:
            # Attach a page reference when the extracted value appears in that page.
            if str(value).lower() in page["text"].lower():
                source_references.append({
                    "field": field,
                    "page": page["page"],
                })
                break

    return {
        "document_id": document_id or path.stem,
        "document_type": doc_type,
        "file_name": path.name,
        "sha256": sha256,
        "extracted_fields": fields,
        "confidence": confidence,
        "source_references": source_references,
        "pages": [
            {
                "page": p["page"],
                "extraction_method": p["extraction_method"],
                "text": p["text"],
            } for p in pages
        ],
    }
