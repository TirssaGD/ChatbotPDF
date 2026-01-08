from pathlib import Path
from src.pdf_loader import load_pdf_by_page
from src.chunking import chunk_documents


def main():
    uploads = Path("data/uploads")
    pdfs = list(uploads.glob("*.pdf"))

    if not pdfs:
        print("============================")
        print("No hay PDFs en data/uploads/")
        print("============================")
        return

    pdf_path = pdfs[0]
    print(f"1. Usando PDF: {pdf_path}")

    docs = load_pdf_by_page(str(pdf_path))
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=200)

    print(f"\n2. Páginas: {len(docs)}")
    print(f"3. Chunks generados: {len(chunks)}")

    # 3 chunks en de ejemplo
    for c in chunks[:3]:
        print("\n" + "=" * 80)
        print(f"Fuente: {c['source']} | Página: {c['page']} | ChunkID: {c['chunk_id']}")
        print(c["text"])


if __name__ == "__main__":
    main()
