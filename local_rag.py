import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
import ollama

# 1. Use your installed nomic-embed-text model for vector embeddings
ollama_ef = OllamaEmbeddingFunction(
    url="http://localhost:11434",
    model_name="nomic-embed-text:latest",
)

# 2. Connect to your local Chroma server on port 8000
client = chromadb.HttpClient(host="localhost", port=8000)

# 3. Create or load your collection
collection = client.get_or_create_collection(
    name="my_local_knowledge",
    embedding_function=ollama_ef,
)

# 4. Store your documents in Chroma
collection.upsert(
    documents=[
        "Our local AI stack runs on Ubuntu 24.04 using ChromaDB on port 8000.",
        "Ollama serves nomic-embed-text for embeddings and llama3.2:3b for chat.",
        "llava:7b is also installed locally for vision and image understanding tasks.",
    ],
    ids=["id1", "id2", "id3"],
)

# 5. Search Chroma for the most relevant context
question = "Which model is installed for image tasks?"
results = collection.query(query_texts=[question], n_results=1)
context = results["documents"][0][0]

# 6. Send the retrieved context + question to your installed llama3.2:3b model
response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": "Answer the question using only the provided context.",
        },
        {
            "role": "user",
            "content": f"Context: {context}\n\nQuestion: {question}",
        },
    ],
)

print("Retrieved Context:", context)
print("Llama 3.2 Answer:", response["message"]["content"])
