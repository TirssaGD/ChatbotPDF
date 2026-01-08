# Genereacion aumentada por recuperacion

from typing import Tuple, List, Dict
from langchain_core.documents import Document

from src.vectorstore import load_chroma_index
from src.llm import get_llm
from src.config import TOP_K


SYSTEM_INSTRUCTIONS = """Eres un asistente que responde SOLO usando el CONTEXTO proporcionado.
Si la respuesta no está en el contexto, di: "No encuentro esa información en el PDF."
Responde en español y de forma clara.
"""

def format_context(docs: List[Document]) -> str:
    # Formato con separadores para que el LLM identifique bien cada fragmento
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        chunk_id = d.metadata.get("chunk_id", "?")
        parts.append(f"[Fuente: {src} | pág {page} | chunk {chunk_id}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def ask_rag(persist_dir: str, question: str, top_k: int = TOP_K) -> Tuple[str, List[Dict]]: #
    """
    Retorna (respuesta, fuentes)
    fuentes: [{"source":..., "page":..., "chunk_id":...}, ...]
    """
    vectordb = load_chroma_index(persist_dir)
    retriever = vectordb.as_retriever(search_kwargs={"k": top_k})  #Bibiotecario del sistema

    retrieved_docs = retriever.invoke(question)
    context = format_context(retrieved_docs)

    llm = get_llm()

    prompt = f"""{SYSTEM_INSTRUCTIONS}

CONTEXTO:
{context}

PREGUNTA:
{question}
"""

    response = llm.invoke(prompt).content

    sources = []
    for d in retrieved_docs:
        sources.append(
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "chunk_id": d.metadata.get("chunk_id"),
            }
        )

    return response, sources
