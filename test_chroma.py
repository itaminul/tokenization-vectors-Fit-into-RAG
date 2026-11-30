import chromadb

# Saves data permanently to a local folder named 'my_chroma_db'
client = chromadb.PersistentClient(path="./my_chroma_db")

collection = client.get_or_create_collection(name="my_docs")
collection.add(
    documents=["Ubuntu 24.04 LTS is great for local AI development."],
    ids=["doc1"]
)

results = collection.query(query_texts=["Linux AI setup"], n_results=1)
print(results["documents"])
