import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
import ollama

ollama_ef = OllamaEmbeddingFunction(
    url="http://localhost:11434",
    model_name="nomic-embed-text:latest",
)
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection(name="doc_db", embedding_function=ollama_ef)

print(f"Connected to doc_db ({collection.count()} chunks ready).\n")

while True:
    query = input("Ask a question (or 'exit'): ").strip()
    if query.lower() in ("exit", "quit"):
        break
    if not query:
        continue

    results = collection.query(query_texts=[query], n_results=3)

    # Unpack the first query's results with [0]
    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]
    metas = results["metadatas"][0]

    print("\n--- Retrieved Sources ---")
    context_parts = []
    for doc, dist, meta in zip(retrieved_docs, distances, metas):
        source = meta.get("source", "unknown")
        page = meta.get("page", "N/A")
        chunk_id = meta.get("chunk_id", "N/A")

        print(f" - {source} | Page {page} | Chunk {chunk_id} | Distance: {dist:.4f}")
        context_parts.append(f"[Source: {source}, Page {page}]\n{doc}")

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise assistant. Answer the user's question using ONLY the provided context. "
                    "Cite the source file name and page number. If the answer is not in the context, say "
                    "'I cannot find that in the provided documents.'"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{chr(10).join(context_parts)}\n\nQuestion: {query}",
            },
        ],
    )
    print(f"\n[Llama 3.2 Answer]\n{response['message']['content']}\n" + "-" * 50)
