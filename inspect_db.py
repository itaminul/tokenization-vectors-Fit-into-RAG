import chromadb

client = chromadb.HttpClient(host="localhost", port=8000)

# List every collection on your running server
print("Collections:", [c.name for c in client.list_collections()])

# View all stored items inside 'doc_db'
col = client.get_collection("doc_db")
data = col.get(include=["documents", "metadatas"])
for doc_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
    print(f"ID: {doc_id} | Meta: {meta} | Text: {text[:60]}...")
