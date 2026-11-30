import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

sample_sentence = "Tokenizaton splits words like 'Dhaka' into smaller pieces!"
token_ids = enc.encode(sample_sentence)

print("--- 1. TOKENIZATION INSPECTION ---")
print(f"Sample Sentence: {sample_sentence}")
print(f"Token count: {len(token_ids)}")
print(f"Token IDs: {token_ids}")
print(f"Decoded Tokens: {[enc.decode([token_id]) for token_id in token_ids]}")

def chunk_by_tokens(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    """Splits text into overlapping chunks based on exact token counts."""
    tokents = enc.encode(text)
    chunks = []
    setp = chunk_size - overlap
    for i in range(0, len(tokents), setp):
        chunk_tokens = tokents[i:i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))
        if i + chunk_size >= len(tokents):
            break
    return chunks
if __name__ == "__main__":
    with open("data/sample.txt", "r") as f:
        sample_text = f.read()
        
        chunks = chunk_by_tokens(sample_text, chunk_size=40, overlap=10)
        print(f"--- 2. CHUNKING RESULT ({len(chunks)} chunks created   ) ---")
        for idx, c in enumerate(chunks):
            print(f"[Chunk {idx}] ({len(enc.encode(c))} tokens): {c.strip()}\n")
            