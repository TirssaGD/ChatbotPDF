#testeo automatizado

from pathlib import Path
from src.rag import ask_rag

def main():
    base = Path("data/chroma_db")
    indexes = [p for p in base.iterdir() if p.is_dir()]

    if not indexes:
        print("===============================================================")
        print("No hay índices en data/chroma_db. Corre scripts/04_build_index.")
        print("===============================================================")
        return

    index_dir = indexes[0]
    print(f"1. Usando índice: {index_dir}")

    questions = [
        "¿Cuál es el objetivo general del proyecto?",
        "¿Qué entregables piden para la entrega 3?",
    ]

    for q in questions:
        print("\n" + "=" * 90)
        print("Pregunta:", q)
        answer, sources = ask_rag(str(index_dir), q)
        print("\n* Respuesta:\n", answer)

        print("\n* Fuentes usadas:")
        for s in sources:
            print(f" - {s['source']} | pág {s['page']} | chunk {s['chunk_id']}")

if __name__ == "__main__":
    main()
