from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents( docs_by_page: List[Dict], chunk_size: int = 1000, chunk_overlap: int = 200 ) -> List[Dict]:
    """
    Recibe docs por página:
      [{"text":..., "page":1, "source":"x.pdf"}, ...]

    Devuelve chunks:
      [{"text":..., "page":1, "source":"x.pdf", "chunk_id":0}, ...]
    """
    splitter = RecursiveCharacterTextSplitter( chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""] )

    chunks: List[Dict] = []
    chunk_id = 0

    for doc in docs_by_page:
        pieces = splitter.split_text(doc["text"])
        for p in pieces:
            p = p.strip()
            if not p:
                continue
            chunks.append(
                {
                    "text": p,
                    "page": doc["page"],
                    "source": doc["source"],
                    "chunk_id": chunk_id,
                }
            )
            chunk_id += 1

    return chunks
