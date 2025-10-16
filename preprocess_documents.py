import os, json
from pathlib import Path
import pdfplumber
from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

def extract_text_from_pdf(path):
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page": i+1, "text": text})
    return pages

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def embed_texts(texts):
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [r.embedding for r in resp.data]

def main():
    pdfs = [
        "data/Bajaj Finserv Investor Presentation - FY2025-26 - Q1.pdf",
        "data/Earnings Call Transcript FY26 - Q1.pdf"
    ]
    docs = []
    for path in pdfs:
        pages = extract_text_from_pdf(path)
        for page in pages:
            chunks = chunk_text(page["text"])
            for i, ch in enumerate(chunks):
                docs.append({
                    "source": Path(path).name,
                    "page": page["page"],
                    "chunk_index": i,
                    "text": ch
                })
    texts = [d["text"] for d in docs]
    embeddings = embed_texts(texts)
    for d, e in zip(docs, embeddings):
        d["embedding"] = e
    Path("data").mkdir(exist_ok=True)
    with open("data/bfs_embeddings.json", "w", encoding="utf-8") as f:
        json.dump(docs, f)
    print(f"✅ Saved {len(docs)} chunks with embeddings")

if __name__ == "__main__":
    main()
