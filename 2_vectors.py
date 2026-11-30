import numpy as np
import ollama

def get_embedding(text: str) -> list[float]:
    response = ollama.embeddings(model="nomic-embed-text:latest", prompt=text)
    return response["embedding"]

def cosing_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute the cosine similarity between two vectors."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

s1 = "How does Chroma store vector embeddings?"
s2 = "Storing numerical vectors inside a local database."
s3 = "How to bake a chocolate cake at home."

v1 = get_embedding(s1)
v2 = get_embedding(s2)
v3 = get_embedding(s3)

print("--- VECTOR INSPECTION ---")

print(f"Vector dimensions: {len(v1)}")
print(f"First 8 numbers : {[round(x, 4) for x in v1[:8]]}\n")

print(f"Related sentance similarity : {cosing_similarity(v1, v2):.4f}")
print(f"Unrelated sentance similarity : {cosing_similarity(v1, v3):.4f}")
