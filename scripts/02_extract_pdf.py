from pathlib import Path
from src.pdf_loader import load_pdf_by_page

def main():
    uploads = Path("data/uploads")
    pdfs = list(uploads.glob("*.pdf"))

    if not pdfs:
        print("============================")
        print("No hay PDFs en data/uploads/")        
        print("   Copia un PDF a esa carpeta y vuelve a ejecutar.")
        print("============================")
        return

    # toma el primero
    pdf_path = pdfs[0]  
    print(f"1. Usando PDF: {pdf_path}")

    docs = load_pdf_by_page(str(pdf_path))

    print(f"\n2. Páginas extraídas: {len(docs)}\n")

    for doc in docs[:3]:               #Itera hasta 3 pag
        print("=" * 80)                
        print(f"Fuente: {doc['source']} | Página: {doc['page']}")
        print(doc["text"])

if __name__ == "__main__":
    main()

