import hashlib, os, time
from pathlib import Path
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from pypdf import PdfReader
from google import genai
from google.genai import types

client = genai.Client()

def embed(texts, task):
    r = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
    )
    M = np.array([e.values for e in r.embeddings])
    return M / np.linalg.norm(M, axis=1, keepdims=True)    # normalize once, at write time

def chunk_words(text, size=200, overlap=40):
    words = text.split()
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < 20 and chunks:      # skip tiny leftover tails
            break
        chunks.append(" ".join(piece))
    return chunks


def clean(text):
    text = text.replace("\x00", "")     # Postgres can't store NUL bytes
    return " ".join(text.split())       # collapse extra spaces/newlines

# 1. Extract + chunk (page by page, so every chunk knows its page number)
rows = []

for pdf in Path("data").glob("*.pdf"):
    for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
        text = clean(page.extract_text() or "")
        for i, chunk in enumerate(chunk_words(text)):
            h = hashlib.sha256(chunk.encode()).hexdigest()
            rows.append((pdf.name, page_no, i, chunk, h))
print(f"{len(rows)} chunks extracted")

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)

    # 2. Skip chunks already stored (idempotent: re-running costs nothing)
    existing = {r[0] for r in conn.execute("SELECT content_hash FROM chunks")}
    new_rows = [r for r in rows if r[4] not in existing]
    print(f"{len(new_rows)} new, {len(rows) - len(new_rows)} already stored")

    # 3. Embed in batches + insert
    BATCH = 50
    for b in range(0, len(new_rows), BATCH):
        batch = new_rows[b:b + BATCH]
        vecs = embed([r[3] for r in batch], "RETRIEVAL_DOCUMENT")
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (source, page, chunk_index, content, content_hash, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (content_hash) DO NOTHING""",
                [(*r, v) for r, v in zip(batch, vecs)],
            )
        conn.commit()
        print(f"  stored {b + len(batch)}/{len(new_rows)}")
        time.sleep(1)     # stay under free-tier rate limits