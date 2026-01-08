import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
from pathlib import Path
from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.embeddings import get_embeddings

#crea la base de datos
def build_chroma_index(documents: List[Document], persist_dir: str) -> Chroma:  #base de datos vectorial...
    embeddings = get_embeddings()

    vectordb = Chroma.from_documents(
        documents=documents,              #Guarda el pdf, texto orig., 
        embedding=embeddings,             # Guarda vectores
        persist_directory=persist_dir 
    )
    return vectordb

def load_chroma_index(persist_dir: str) -> Chroma:         #Carga la base da datos
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
