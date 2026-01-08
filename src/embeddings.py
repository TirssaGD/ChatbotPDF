from langchain_ollama import OllamaEmbeddings
from src.config import OLLAMA_BASE_URL, EMBED_MODEL

def get_embeddings():
    return OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL
    )

