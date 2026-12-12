import numpy as np
from google import genai
from google.genai import types

client = genai.Client()
MODEL = "gemini-3.8-flash"

docs = [
    "Refunds for failed UPI payments are auto-credited within 48 hours.",
    "Merchants can download settlement reports from the business dashboard.",
    "KYC requires PAN and Aadhaar verification before wallet upgrades.",
    "The soundbox announces every payment received in the local language.",
    "Customer support is available 24x7 via in-app chat.",
]

def embed(texts, task) :
    r = client.models.embed_content(
        model = "gemini-embedding-001",
        contents = texts,
        config = types.EmbedContentConfig(task_type=task, output_dimensionality=768),
    )
    return np.array([e.values for e in r.embeddings])

doc_vecs = embed(docs, "RETRIEVAL_DOCUMENT")

def cosine(q,M):
    return (M @ q) / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))

while True:
    q = input("\nAsk : ")
    scores = cosine(embed([q],"RETRIEVAL_QUERY")[0], doc_vecs)
    top = scores.argsort()[::-1][:2]
    for i in top:
        print(f" {scores[i]:.3f} | {docs[i]}")

    context = "\n".join(docs[i] for i in top)
    prompt = (f"Answer ONLY from the context. If the answer isn't there, say you don't know.\n"
              f"Context:\n{context}\n\nQuestion: {q}")
    print("\nAnswer:", client.models.generate_content(
        model = MODEL,
        contents = prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        ),
        ).text)