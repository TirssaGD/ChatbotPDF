from langchain_ollama import ChatOllama
from src.config import OLLAMA_BASE_URL, LLM_MODEL

def get_llm(temperature: float = 0.1): #creatividad, aleatoriedad
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )
