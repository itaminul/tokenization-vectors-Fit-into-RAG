import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
import ollama
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")


def smart_chunker(text: str, chunk_size: int = 60, overlap: int = 15) -> list[str]:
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


# ১. একটি বাস্তব ডকুমেন্ট
office_policy = """
TechBangla Ltd. Office Policy 2026:
1. Working Hours: Our office runs from Sunday to Thursday, 9:30 AM to 6:00 PM. Friday and Saturday are weekly holidays.
2. Leave Policy: Every permanent employee gets 14 days of casual leave and 14 days of sick leave per year.
3. Remote Work: Employees can work from home up to 2 days per week with prior approval from their team lead.
4. Lunch & Snacks: Free lunch is served at 1:30 PM in the 4th-floor cafeteria for all on-site staff.
"""

# ২. Chroma ও Ollama কানেক্ট করা
ollama_ef = OllamaEmbeddingFunction(
    url="http://localhost:11434",
    model_name="nomic-embed-text:latest",
)
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection(name="policy_db", embedding_function=ollama_ef)

# পুরনো ডাটা মুছে নতুন করে ইনডেক্স করা
collection.delete(where={"source": "policy_2026"})
chunks = smart_chunker(office_policy, chunk_size=55, overlap=12)

collection.add(
    documents=chunks,
    ids=[f"pol_{i}" for i in range(len(chunks))],
    metadatas=[{"source": "policy_2026", "chunk_id": i} for i in range(len(chunks))],
)
print(f"Policy indexed into 'policy_db' ({len(chunks)} chunks).\n")

# ৩. প্রশ্নোত্তর ও Hallucination পরীক্ষা
MAX_DISTANCE = 0.48  # এর চেয়ে বেশি দূরত্ব হলে তথ্য বাতিল হবে

while True:
    query = input("Ask a question (or 'exit' to quit): ").strip()
    if query.lower() in ("exit", "quit"):
        break

    results = collection.query(query_texts=[query], n_results=2)
    docs = results["documents"][0]
    dists = results["distances"][0]

    valid_context = []
    print("\n--- Search Diagnostics ---")
    for doc, dist in zip(docs, dists):
        if dist <= MAX_DISTANCE:
            print(f" [ACCEPTED] Distance: {dist:.4f} -> {doc[:55]}...")
            valid_context.append(doc)
        else:
            print(f" [REJECTED] Distance: {dist:.4f} -> (Irrelevant, hence omitted)")

    # যদি কোনো প্রাসঙ্গিক তথ্য না পাওয়া যায়, তবে LLM-কে কল করারই দরকার নেই!
    if not valid_context:
      print("\n[AI Response]: Sorry, I do not have any information on this topic in my documentation.\n" + "-" * 50)
    continue

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question strictly using ONLY the provided context. "
                    "Do not use outside knowledge or guess. If the answer is missing, say 'Information not found in document.'"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{chr(10).join(valid_context)}\n\nQuestion: {query}",
            },
        ],
    )
    print(f"\n[AI Response]: {response['message']['content']}\n" + "-" * 50)
