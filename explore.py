import numpy as np
from google import genai
from google.genai import types

client = genai.Client()
np.set_printoptions(precision=4, suppress=True)

docs = [
    "Refunds for failed UPI payments are auto-credited within 48 hours.",
    "The soundbox announces every payment received in the local language.",
    "Customer support is available 24x7 via in-app chat.",
]
question = "My payment failed, when do I get money back?"

def embed(texts, task):
    r = client.models.embed_content(

        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=768),
    )
    return np.array([e.values for e in r.embeddings])

M = embed(docs, "RETRIEVAL_DOCUMENT")
q = embed([question], "RETRIEVAL_QUERY")[0]

print("=== STEP 1: What do the vectors look like? ===")
print("M shape:", M.shape, " -> (num_docs, dimensions)")
print("q shape:", q.shape)
print("First 8 numbers of q:     ", q[:8])
for i, d in enumerate(docs):
    print(f"First 8 numbers of doc {i}: ", M[i][:8], " |", d[:40])


print("\n=== STEP 2: Cosine for ONE doc, by hand (doc 0) ===")
d = M[0]
print("Element-wise products, first 8 dims (q[i] * d[i]):", (q * d)[:8])
dot = np.sum(q * d)                 # add up all 768 products
print(f"Dot product (sum of all 768 products): {dot:.4f}")
len_q = np.sqrt(np.sum(q ** 2))     # Pythagoras in 768 dimensions
len_d = np.sqrt(np.sum(d ** 2))
print(f"Length of q: {len_q:.4f}   Length of doc 0: {len_d:.4f}")
print(f"Cosine = {dot:.4f} / ({len_q:.4f} x {len_d:.4f}) = {dot / (len_q * len_d):.4f}")

print("\n=== STEP 3: Same thing for ALL docs at once (vectorized) ===")
dots = M @ q
lengths = np.linalg.norm(M, axis=1)
print("M @ q (dot with each doc):  ", dots)
print("Length of each doc:          ", lengths)
print("Length of q:                 ", np.linalg.norm(q))

scores = dots / (lengths * np.linalg.norm(q))
print("Cosine scores:               ", scores)

print("\n=== STEP 4: Which dimensions contributed most to doc 0's match? ===")
products = q * M[0]
top_dims = np.argsort(products)[::-1][:5]
for dim in top_dims:
    print(f"dim {dim:3d}: q={q[dim]:+.4f}  doc={M[0][dim]:+.4f}  product={products[dim]:+.4f}")

print("\n=== STEP 5: Similarity of every doc vs every doc ===")
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)   # normalize rows to length 1
print(Mn @ Mn.T)
print("(Diagonal = 1.0 -> each doc vs itself)")