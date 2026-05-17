import pdfplumber
from docx import Document
import io

def extract_pdf(file) -> str:
    """Extracts text from a PDF file using pdfplumber."""
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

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
