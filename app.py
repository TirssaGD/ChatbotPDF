import os
import shutil
from pathlib import Path
from datetime import datetime

import streamlit as st
from langchain_core.documents import Document

from src.pdf_loader import load_pdf_by_page
from src.chunking import chunk_documents
from src.vectorstore import build_chroma_index
from src.rag import ask_rag
from src.config import UPLOADS_DIR, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

os.environ["ANONYMIZED_TELEMETRY"] = "False"


def safe_folder_name(name: str) -> str:     #Guarda el nombre del pdf
    return Path(name).stem.replace(" ", "_")


def delete_file_safely(path: Path) -> bool:    #pasamos la ruta y podemos borrar el pdf
    try:
        path.unlink()
        return True
    except Exception as e:
        st.error(f"No se pudo borrar el archivo: {path.name}\n\n{e}")
        return False


def delete_dir_safely(path: Path) -> bool:           #Borrar el directorio del pdf
    try:
        shutil.rmtree(path)
        return True
    except Exception as e:
        st.error(f"No se pudo borrar la carpeta: {path}\n\n{e}")
        return False


def index_pdf(pdf_path: Path) -> Path:               
    pages = load_pdf_by_page(str(pdf_path))
    chunks = chunk_documents(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    docs = [
        Document(
            page_content=c["text"],
            metadata={"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]},
        )
        for c in chunks
    ]

    base_name = safe_folder_name(pdf_path.name)
    index_dir = Path(CHROMA_DIR) / base_name

    
    if index_dir.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        index_dir = Path(CHROMA_DIR) / f"{base_name}__{stamp}"

    index_dir.mkdir(parents=True, exist_ok=True)
    build_chroma_index(docs, persist_dir=str(index_dir))
    return index_dir


st.set_page_config(page_title="Chat con PDF", layout="wide")
st.title("📄🤖 Chat con PDF")

# Estado
if "index_dir" not in st.session_state:
    st.session_state.index_dir = None
if "chat" not in st.session_state:
    st.session_state.chat = []  # [{"role":"user/assistant", "content":... , "sources":[...]}]


with st.sidebar:
    # Subida de PDF + Indexado 
    st.header("📌 Documento")
    uploaded = st.file_uploader("Sube un PDF", type=["pdf"])

    if uploaded:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = Path(UPLOADS_DIR) / uploaded.name
        pdf_path.write_bytes(uploaded.getbuffer())
        st.success(f"PDF guardado: {pdf_path.name}")

        if st.button("⚙️ Indexar PDF"):
            with st.spinner("Indexando (embeddings + base vectorial)..."):
                idx = index_pdf(pdf_path)
                st.session_state.index_dir = str(idx)
            st.success("✅ Índice listo")
            st.rerun()

    st.divider()

    # Selección de índice existente 
    st.header("📂 Índices existentes")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted([p for p in CHROMA_DIR.iterdir() if p.is_dir()], key=lambda p: p.name.lower())

    if existing:
        choice = st.selectbox("Selecciona un índice", [p.name for p in existing])
        if st.button("Usar índice seleccionado"):
            st.session_state.index_dir = str(CHROMA_DIR / choice)
            st.success(f"✅ Usando: {choice}")
            st.rerun()
    else:
        st.info("Aún no hay índices. Sube un PDF y presiona 'Indexar PDF'.")

    st.divider()

    # Borrado de PDFs (y sus índices)
    st.header("🗑️ Borrar PDFs")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(UPLOADS_DIR.glob("*.pdf"), key=lambda p: p.name.lower())

    if not pdf_files:
        st.info("No hay PDFs guardados en data/uploads.")
    else:
        pdf_choice = st.selectbox("Selecciona un PDF para borrar", [p.name for p in pdf_files])
        also_delete_index = st.checkbox("Borrar también el/los índice(s) asociado(s)", value=True)

        if st.button("🗑️ Eliminar PDF seleccionado", type="primary"):
            pdf_path = UPLOADS_DIR / pdf_choice

            # 1) Borrar índices asociados (base + versiones con timestamp)
            if also_delete_index:
                index_base = safe_folder_name(pdf_choice)
                matching_indexes = sorted(
                    [p for p in Path(CHROMA_DIR).glob(f"{index_base}*") if p.is_dir()],
                    key=lambda p: p.name.lower(),
                )

                # Si el índice actual está en la lista, lo soltamos antes de borrar
                current = Path(st.session_state.index_dir).resolve() if st.session_state.get("index_dir") else None
                if current:
                    for idx in matching_indexes:
                        if current == idx.resolve():
                            st.session_state.index_dir = None
                            st.warning("El índice en uso fue deseleccionado para poder borrarlo.")
                            break

                if matching_indexes:
                    deleted = 0
                    for idx in matching_indexes:
                        if delete_dir_safely(idx):
                            deleted += 1
                    st.success(f"✅ Índices borrados: {deleted}")
                else:
                    st.info("No se encontraron índices asociados a ese PDF.")

            # 2) Borrar el PDF
            if delete_file_safely(pdf_path):
                st.success(f"✅ PDF borrado: {pdf_choice}")

            st.rerun()

    st.divider()

    # Limpiar chat
    if st.button("🧹 Limpiar chat"):
        st.session_state.chat = []
        st.rerun()


# Chat principal
if not st.session_state.index_dir:
    st.warning("Sube e indexa un PDF (o selecciona un índice existente) para empezar.")
else:
    # Mostrar historial
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📌 Fuentes"):
                    for s in msg["sources"]:
                        st.write(f"- {s['source']} | pág {s['page']} | chunk {s['chunk_id']}")

    # Input
    user_q = st.chat_input("Escribe tu pregunta sobre el PDF...")
    if user_q:
        st.session_state.chat.append({"role": "user", "content": user_q})

        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                answer, sources = ask_rag(st.session_state.index_dir, user_q)
                st.markdown(answer)
                with st.expander("📌 Fuentes"):
                    for s in sources:
                        st.write(f"- {s['source']} | pág {s['page']} | chunk {s['chunk_id']}")

        st.session_state.chat.append({"role": "assistant", "content": answer, "sources": sources})
