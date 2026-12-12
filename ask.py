import os
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types

client = genai.Client()
MODEL = "gemini-3.8-flash"
TOP_K = 5
THRESHOLD = 0.60      # placeholder, we'll calibrate it from your scores

def embed_query(q):
    r = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[q],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
    )
    v = np.array(r.embeddings[0].values)
    return v / np.linalg.norm(v)

conn = psycopg.connect(os.environ["DATABASE_URL"])
register_vector(conn)

while True:
    q = input("\nAsk: ")
    qv = embed_query(q)

    # <=> is pgvector's cosine DISTANCE (0 = identical). similarity = 1 - distance
    rows = conn.execute(
        """SELECT source, page, content, 1 - (embedding <=> %s) AS score
           FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
        (qv, qv, TOP_K),
    ).fetchall()

    for i, (src, page, content, score) in enumerate(rows, 1):
        keep = "✓" if score >= THRESHOLD else "✗"
        print(f"  {keep} [{i}] {score:.3f} | {src} p.{page} | {content[:70]}...")

    kept = [(i, r) for i, r in enumerate(rows, 1) if r[3] >= THRESHOLD]
    if not kept:
        print("\nAnswer: I couldn't find this in the documents.")
        continue

    context = "\n\n".join(f"[{i}] (source: {s}, page {p})\n{c}" for i, (s, p, c, _) in kept)
    prompt = f"""Answer the question using ONLY the numbered sources below.
Cite the sources you used inline, like [1] or [3].
If the sources don't contain the answer, say "I don't know".

{context}

Question: {q}"""

    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        ),
    )
    print("\nAnswer:", resp.text)