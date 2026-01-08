from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader


def load_pdf_by_page(pdf_path: str) -> List[Dict]: # Carga el df
    pdf_path = Path(pdf_path)                      # Obtiene la ruta del pdf
    reader = PdfReader(pdf_path)                   # Lee el pdf

    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()                # Extraemos el texto de la pag.
        if not text:                              # Si hay texto se agrega a doc
            continue

        documents.append(
            {
                "text": text.strip(),
                "page": i + 1,
                "source": pdf_path.name,
            }
        )

    return documents
