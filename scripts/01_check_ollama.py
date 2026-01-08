import requests

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.1:8b"

def main():
    # 1) Check server
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except Exception as e:
        print("============================")
        print("No puedo conectar con Ollama en", OLLAMA_URL)
        print("============================")
        raise

    # 2) Simple generation test
    payload = {
        "model": MODEL,
        "prompt": "Di hola en una sola línea y menciona 'OK'.",
        "stream": False,
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    print("Ollama OK")
    print("Modelo:", MODEL)
    print("Respuesta:\n", data.get("response", "").strip())

if __name__ == "__main__":
    main()
