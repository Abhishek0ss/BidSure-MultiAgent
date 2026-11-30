# modules/pdf_reader.py
import fitz
import io
import logging
import pytesseract
from PIL import Image, ImageOps

from agents.internal.monitoring import log_event, sanitize_text

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def preprocess_and_ocr(pil_image) -> str:

    # Convert to grayscale
    image = ImageOps.grayscale(pil_image)
    
    # Scale up small or faint text layers to drastically improve accuracy
    if image.width < 1500:
        image = image.resize(
            (image.width * 2, image.height * 2), 
            Image.Resampling.LANCZOS
        )
        
    # --psm 3 handles automatic layout and column structural flows perfectly
    text = pytesseract.image_to_string(
        image,
        lang="eng",
        config="--oem 3 --psm 3"
    )
    return text.strip()

def extract_pdf_pages(pdf_path: str) -> list:

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        log_event(
            "pdf_open_failed",
            level=logging.ERROR,
            operation="extract_pdf_pages",
            status="failed",
            error_type=type(e).__name__,
            error_summary=sanitize_text(e),
        )
        print(f"PDF Open Error ({pdf_path}): {e}")
        return []

    if getattr(doc, "is_encrypted", False):
        log_event(
            "pdf_encrypted",
            level=logging.WARNING,
            operation="extract_pdf_pages",
            status="blocked",
            error_type="EncryptedPDF",
        )
        print(f"Encrypted PDF cannot be read without password: {pdf_path}")
        doc.close()
        return []

    pages = []

    try:
        for page_num in range(len(doc)):
            text = ""
            try:
                page = doc[page_num]

                # Pull direct digital text streams if present
                text = page.get_text("text").strip()

                # OCR fallback gate (executed if page is scanned or contains broken font maps)
                if len(text) < 50:
                    has_visuals = bool(page.get_images() or page.get_drawings())
                    if text or has_visuals:
                        print(f"OCR Full Page Render Fallback -> Page {page_num + 1}")

                        # Avoid extracting raw object streams. Render the entire page layout
                        pix = page.get_pixmap(dpi=150, alpha=False)
                        image = Image.open(io.BytesIO(pix.tobytes("png")))

                        text = preprocess_and_ocr(image)
            except Exception as e:
                log_event(
                    "pdf_page_error",
                    level=logging.ERROR,
                    operation="extract_pdf_pages",
                    status="failed",
                    error_type=type(e).__name__,
                    page_number=page_num + 1,
                    error_summary=sanitize_text(e),
                )
                print(f"PDF Page Extraction Error ({pdf_path}, page {page_num + 1}): {e}")
                text = ""

            pages.append({
                "page": page_num + 1,
                "text": text
            })
    finally:
        doc.close()

    return pages