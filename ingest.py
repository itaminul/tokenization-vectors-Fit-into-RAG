import os
import glob
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from pypdf import PdfReader
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    tokens = enc.encode(text)
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(tokens), step):
        chunk = enc.decode(tokens[i : i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(tokens):
            break
    return chunks


def load_file(filepath: str) -> list[tuple[str, int]]:
    """Returns a list of (text, page_number) tuples."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(filepath)
        return [(page.extract_text() or "", idx + 1) for idx, page in enumerate(reader.pages)]
    else:
        with open(filepath, "r", encoding="utf-8") as f:
            return [(f.read(), 1)]


ollama_ef = OllamaEmbeddingFunction(
    url="http://localhost:11434",
    model_name="nomic-embed-text:latest",
)
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection(name="doc_db", embedding_function=ollama_ef)

# Index all .txt, .md, and .pdf files inside ./data
files = glob.glob("data/*.*")
for filepath in files:
    filename = os.path.basename(filepath)
    # Remove old chunks for this file so stale data never lingers
    collection.delete(where={"source": filename})

    docs, ids, metas = [], [], []
    chunk_counter = 0

    for page_text, page_num in load_file(filepath):
        for chunk in chunk_text(page_text):
            docs.append(chunk)
            ids.append(f"{filename}_chunk_{chunk_counter}")
            metas.append({
                "source": filename,
                "page": page_num,
                "chunk_id": chunk_counter,
            })
            chunk_counter += 1

    if docs:
        collection.add(documents=docs, ids=ids, metadatas=metas)
        print(f"Indexed '{filename}': {len(docs)} chunks.")

print(f"\nTotal vectors in doc_db: {collection.count()}")
