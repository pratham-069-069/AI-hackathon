import pdfplumber
from docx import Document
import fitz  # PyMuPDF
import os
import base64
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini Client for OCR fallback
_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def extract_pdf_pdfplumber(file) -> str:
    """Extracts text from a PDF file using pdfplumber."""
    file.seek(0)
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def extract_pdf_pymupdf(file) -> str:
    """Extracts text from a PDF using PyMuPDF (handles more PDF types)."""
    file.seek(0)
    pdf_bytes = file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    doc.close()
    return text


def extract_pdf_gemini_ocr(file) -> str:
    """
    Extracts text from a scanned PDF by rendering pages as images
    and using Gemini's vision to read the text. No Tesseract needed.
    """
    file.seek(0)
    pdf_bytes = file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    all_text = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        # Render page to PNG at 200 DPI (good balance of quality vs size)
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")

        # Send image to Gemini for text extraction
        response = _client.models.generate_content(
            model='gemini-2.0-flash',
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        types.Part.from_text(
                            text="Extract ALL text from this resume/document image exactly as written. "
                            "Preserve the structure and formatting. Return ONLY the extracted text, nothing else."
                        ),
                    ]
                )
            ],
        )
        if response.text:
            all_text.append(response.text)

    doc.close()
    return "\n".join(all_text)


def extract_pdf(file) -> str:
    """
    Extracts text from a PDF using multiple strategies:
    1. pdfplumber (best for text-based PDFs with tables/structure)
    2. PyMuPDF text extraction (handles more formats and encodings)
    3. Gemini Vision OCR (for scanned/image-based PDFs)
    """
    # Strategy 1: pdfplumber
    text = extract_pdf_pdfplumber(file)
    if text.strip():
        return text

    # Strategy 2: PyMuPDF
    text = extract_pdf_pymupdf(file)
    if text.strip():
        return text

    # Strategy 3: Gemini Vision OCR (no Tesseract needed!)
    text = extract_pdf_gemini_ocr(file)
    if text.strip():
        return text

    raise ValueError(
        "Could not extract any text from the PDF. The file might be empty."
    )


def extract_docx(file) -> str:
    """Extracts text from a DOCX file using python-docx."""
    doc = Document(file)
    return "\n".join([para.text for para in doc.paragraphs])


def extract_text(file, filename: str) -> str:
    """Helper function to extract text based on file extension."""
    if filename.lower().endswith('.pdf'):
        return extract_pdf(file)
    elif filename.lower().endswith('.docx'):
        return extract_docx(file)
    else:
        raise ValueError("Unsupported file format. Please upload PDF or DOCX.")
