from pathlib import Path
from io import BytesIO
import fitz  # PyMuPDF
from docx import Document
import pandas as pd


class DocumentLoader:
    SUPPORTED_FORMATS = [".pdf", ".docx", ".txt", ".csv"]

    def load(self, file):
        """
        Supports:
        1. Django uploaded file
        2. Local file path
        """

        if not file:
            return ""

        # Django uploaded file
        if hasattr(file, "name") and hasattr(file, "read"):
            extension = Path(file.name).suffix.lower()
        else:
            file = Path(file)

            if not file.exists():
                raise FileNotFoundError(f"File not found: {file}")

            extension = file.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file format: {extension}")

        if extension == ".pdf":
            return self.read_pdf(file)

        if extension == ".docx":
            return self.read_docx(file)

        if extension == ".txt":
            return self.read_txt(file)

        if extension == ".csv":
            return self.read_csv(file)

        return ""

    def read_pdf(self, file):
        text = ""

        if hasattr(file, "read"):
            pdf_data = file.read()
            pdf = fitz.open(stream=pdf_data, filetype="pdf")
        else:
            pdf = fitz.open(file)

        for page in pdf:
            text += page.get_text() + "\n"

        pdf.close()
        return text.strip()

    def read_docx(self, file):
        if hasattr(file, "read"):
            file_data = BytesIO(file.read())
            doc = Document(file_data)
        else:
            doc = Document(file)

        text = []

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text)

        return "\n".join(text)

    def read_txt(self, file):
        if hasattr(file, "read"):
            return file.read().decode("utf-8", errors="ignore")

        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def read_csv(self, file):
        df = pd.read_csv(file)
        return df.to_string(index=False)