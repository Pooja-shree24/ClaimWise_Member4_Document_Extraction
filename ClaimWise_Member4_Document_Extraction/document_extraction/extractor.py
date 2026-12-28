
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import fitz
import pytesseract
from PIL import Image, ImageOps, ImageEnhance


SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg",
    ".tif", ".tiff", ".bmp"
}


DOCUMENT_HINTS = {
    "repair_invoice": [
        "invoice", "bill to", "grand total",
        "amount due", "garage"
    ],
    "policy_document": [
        "insurance policy", "policy number",
        "policy period", "insured"
    ],
    "claim_form": [
        "claim form", "claimant",
        "date of loss", "claim number"
    ],
    "accident_report": [
        "accident", "police", "fir",
        "incident", "date of occurrence"
    ],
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


def extract_text_from_file(
    file_path: str | Path,
    tesseract_cmd: str | None = None
) -> tuple[str, list[dict[str, Any]]]:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    page_results = []

    if path.suffix.lower() == ".pdf":

        pdf = fitz.open(path)

        try:
            for index, page in enumerate(pdf, start=1):

                text = _normalize_text(page.get_text("text"))
                extraction_method = "pdf_text"

                if len(text) < 25:
                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False
                    )

                    image = Image.open(
                        io.BytesIO(pix.tobytes("png"))
                    )

                    text = _normalize_text(
                        pytesseract.image_to_string(
                            _preprocess_image(image)
                        )
                    )

                    extraction_method = "ocr"

                page_results.append({
                    "page": index,
                    "text": text,
                    "extraction_method": extraction_method,
                })

        finally:
            pdf.close()

    else:

        image = Image.open(path)

        text = _normalize_text(
            pytesseract.image_to_string(
                _preprocess_image(image)
            )
        )

        page_results.append({
            "page": 1,
            "text": text,
            "extraction_method": "ocr",
        })

    combined = "\n".join(
        page["text"] for page in page_results
    )

    return combined, page_results


def _find_first(
    patterns: list[str],
    text: str
) -> str | None:

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1).strip(" .,:;-")

    return None


def _get_labeled_value(
    lines: list[str],
    label_pattern: str,
    value_pattern: str
) -> str | None:

    for index, line in enumerate(lines):

        match = re.search(
            label_pattern,
            line,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        # First check if value is on the same line.
        remainder = line[match.end():].strip(" :-")

        if remainder:
            value_match = re.search(
                value_pattern,
                remainder,
                flags=re.IGNORECASE
            )

            if value_match:
                return value_match.group(0).strip()

        # Otherwise check the following non-label lines.
        for candidate in lines[index + 1:]:

            if re.search(
                r"^(invoice\s*(?:no|number|#)|invoice\s+date|"
                r"vehicle\s*(?:no|number|#)|grand\s+total|"
                r"total\s+amount|amount\s+due)\s*[:\-]?$",
                candidate,
                re.IGNORECASE
            ):
                continue

            value_match = re.fullmatch(
                value_pattern,
                candidate,
                flags=re.IGNORECASE
            )

            if value_match:
                return value_match.group(0).strip()

    return None


def _normalize_vehicle_number(value: str) -> str:

    value = re.sub(r"\s+", "", value).upper()

    # Correct common OCR confusion:
    # TNO9AB1234 -> TN09AB1234
    if (
        len(value) >= 4
        and value[:2].isalpha()
        and value[2] == "O"
        and value[3].isdigit()
    ):
        value = value[:2] + "0" + value[3:]

    return value


def extract_fields(
    text: str
) -> tuple[dict[str, Any], dict[str, float]]:

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    fields: dict[str, Any] = {}
    confidence: dict[str, float] = {}

    # Invoice number
    invoice_number = _get_labeled_value(
        lines,
        r"(?:invoice|bill)\s*(?:no|number|#)",
        r"[A-Z0-9][A-Z0-9/-]{3,}"
    )

    if not invoice_number:
        invoice_number = _find_first(
            [
                r"(?:invoice|bill)\s*(?:no|number|#)\s*[:\-]\s*([A-Z0-9/-]{4,})"
            ],
            text
        )

    fields["invoice_number"] = invoice_number

    # Vehicle number
    vehicle_number = _get_labeled_value(
        lines,
        r"vehicle\s*(?:no|number|#)",
        r"[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4}"
    )

    if not vehicle_number:
        vehicle_match = re.search(
            r"\b[A-Z]{2}O?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4}\b",
            text,
            re.IGNORECASE
        )

        if vehicle_match:
            vehicle_number = vehicle_match.group(0)

    if vehicle_number:
        vehicle_number = _normalize_vehicle_number(
            vehicle_number
        )

    fields["vehicle_number"] = vehicle_number

    # Policy number
    policy_number = _get_labeled_value(
        lines,
        r"policy\s*(?:no|number|#)",
        r"[A-Z0-9/-]{4,}"
    )

    if not policy_number:
        policy_number = _find_first(
            [
                r"policy\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9/-]+)"
            ],
            text
        )

    fields["policy_number"] = policy_number

    # Invoice date
    date_pattern = (
        r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|\d{4}[/-]\d{1,2}[/-]\d{1,2})"
    )

    invoice_date = _get_labeled_value(
        lines,
        r"invoice\s+date",
        date_pattern
    )

    if not invoice_date:
        invoice_date = _find_first(
            [
                r"(?:invoice\s+date|date)\s*[:\-]?\s*"
                + r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
                r"(?:invoice\s+date|date)\s*[:\-]?\s*"
                + r"(\d{4}[/-]\d{1,2}[/-]\d{1,2})"
            ],
            text
        )

    fields["invoice_date"] = invoice_date

    # Total amount
    amount_pattern = (
        r"(?:₹|rs\.?|inr)?\s*"
        r"[\d,]+(?:\.\d{1,2})?"
    )

    amount = _get_labeled_value(
        lines,
        r"grand\s+total|total\s+amount|amount\s+due|net\s+amount|total",
        amount_pattern
    )

    if not amount:
        amount = _find_first(
            [
                r"(?:grand\s+total|total\s+amount|amount\s+due|"
                r"net\s+amount|total)\s*[:\-]?\s*"
                r"(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d{1,2})?)"
            ],
            text
        )

    if amount:
        try:
            amount = float(
                re.sub(
                    r"^(?:₹|rs\.?|inr)\s*",
                    "",
                    amount,
                    flags=re.IGNORECASE
                ).replace(",", "")
            )
        except ValueError:
            pass

    fields["total_amount"] = amount

    # Garage name
    garage_name = next(
        (
            line for line in lines
            if any(
                word in line.lower()
                for word in [
                    "garage",
                    "motors",
                    "workshop",
                    "service center",
                    "service centre"
                ]
            )
            and "tax invoice" not in line.lower()
        ),
        None
    )

    if not garage_name:
        garage_name = _find_first(
            [
                r"(?:garage|workshop|service\s+center|service\s+centre)"
                r"\s*[:\-]?\s*([A-Za-z0-9 &.,'-]{3,})"
            ],
            text
        )

    fields["garage_name"] = garage_name

    # Heuristic extraction indicators, not calibrated probabilities.
    for field, value in fields.items():
        confidence[field] = (
            0.85 if value is not None else 0.0
        )

    return fields, confidence


def process_document(
    file_path: str | Path,
    document_id: str | None = None,
    tesseract_cmd: str | None = None
) -> dict[str, Any]:

    path = Path(file_path)

    raw_bytes = path.read_bytes()

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    text, pages = extract_text_from_file(
        path,
        tesseract_cmd=tesseract_cmd
    )

    fields, confidence = extract_fields(text)

    doc_type = identify_document_type(text)

    source_references = []

    for field, value in fields.items():

        if value is None:
            continue

        for page in pages:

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
                "page": page["page"],
                "extraction_method": page["extraction_method"],
                "text": page["text"],
            }
            for page in pages
        ],
    }
