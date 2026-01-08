from pathlib import Path

# Ollama local
OLLAMA_BASE_URL = "http://localhost:11434"

# Modelos
#LLM_MODEL = "llama3.1:8b"
LLM_MODEL = "mistral:7b"
EMBED_MODEL = "nomic-embed-text"                       #Convierte el texto en vectores

# Rutas
PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Chunking (los mismos que ya venimos usando)
# CHUNK_SIZE = 1000
# CHUNK_OVERLAP = 200
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval (lo usaremos en el paso 5)
TOP_K = 5
#TOP_K = 3
