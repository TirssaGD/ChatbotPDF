import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import shutil
from pathlib import Path

from langchain_core.documents import Document

from src.pdf_loader import load_pdf_by_page
from src.chunking import chunk_documents
from src.vectorstore import build_chroma_index
from src.config import UPLOADS_DIR, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def safe_folder_name(name: str) -> str:              #
    return Path(name).stem.replace(" ", "_")


def main():
    pdfs = list(Path(UPLOADS_DIR).glob("*.pdf"))       #Creamos la varaiable lista pdf's que contiene los archivos
    if not pdfs:
        print("============================")
        print("No hay PDFs en data/uploads/")
        print("============================")
        return

    pdf_path = pdfs[0]
    print(f"1. Usando PDF: {pdf_path}")

    # 1) Load PDF pages
    pages = load_pdf_by_page(str(pdf_path))
    print(f"2. Páginas extraídas: {len(pages)}")

    # 2) Chunk
    chunks = chunk_documents(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    print(f"3. Chunks generados: {len(chunks)}")

    # 3) Convierte en docuemntos de LangChain (texto + metadata)
    docs = [
        Document(
            page_content=c["text"],
            metadata={
                "source": c["source"],
                "page": c["page"],
                "chunk_id": c["chunk_id"],
            },
        )
        for c in chunks
    ]

    # 4) Persist directory per PDF
    index_dir = Path(CHROMA_DIR) / safe_folder_name(pdf_path.name) #Ordena para que no se siem¿rda el programa

    # Re-crear índice desde cero (para evitar mezclas)
    if index_dir.exists():
        shutil.rmtree(index_dir)

    index_dir.mkdir(parents=True, exist_ok=True)

    # 5) Build index
    build_chroma_index(docs, persist_dir=str(index_dir))

    print("\nÍndice creado y guardado en:")
    print(f"   {index_dir}")


if __name__ == "__main__":
    main()
