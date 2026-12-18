import os, time
import numpy as np
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types
from google.genai import errors
import json
import logging


log = logging.getLogger("core")

# ---- Config (env vars, so you can tune without code changes) ----
MODELS = os.getenv("LLM_MODELS", "gemini-3.8-flash").split(",")   # comma-separated fallback list
EMBED_MODEL = "gemini-embedding-001"
TOP_K = int(os.getenv("TOP_K", 5))
CANDIDATES = 50                      # how many each search returns before fusion
THRESHOLD = float(os.getenv("THRESHOLD", 0.55))
RERANK_POOL = 40
RERANK_MODEL = os.getenv("RERANK_MODEL", "gemini-3.1-flash-lite")
_down_until = {}          # model -> time until which we skip it
COOLDOWN_S = 60

client = genai.Client(http_options=types.HttpOptions(
    timeout=15_000,                                        # 15 s per attempt
    retry_options=types.HttpRetryOptions(attempts=2),      # at most 2 tries, then fall back
))

rerank_client = genai.Client(http_options=types.HttpOptions(
    timeout=10_000, retry_options=types.HttpRetryOptions(attempts=1)))

pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=5,

                      configure=register_vector, open=True)

PROMPT = """Answer the question using ONLY the numbered sources below.
Cite the sources you used inline, like [1] or [3].
If the sources don't contain the answer, say "I don't know".

{context}

Question: {question}"""

def rerank(q, chunks, keep):
    """Returns (chunks, reranked_flag). Falls back to RRF order on failure."""
    listing = "\n\n".join(f"[{i}] {c['content'][:400]}" for i, c in enumerate(chunks))
    prompt = f"""Below are numbered passages. Pick the {keep} passages that best answer the question,
most useful first. Return only JSON like {{"best": [12, 3, 7, 0, 5]}} using the passage numbers.

Question: {q}

{listing}"""
    try:
        resp = rerank_client.models.generate_content(
            model=RERANK_MODEL, contents=prompt,
            config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
        picked = json.loads(resp.text)["best"]
    except Exception as e:
        log.warning("rerank failed: %r", e)

        return chunks[:keep], False

    # Validate: keep only real, unique passage numbers
    seen, order = set(), []
    for i in picked:
        if isinstance(i, int) and 0 <= i < len(chunks) and i not in seen:
            seen.add(i)
            order.append(i)
    if not order:
        log.warning("rerank returned no valid ids: %r", picked)
        return chunks[:keep], False

    # If it picked fewer than `keep`, top up from the RRF order
    for i in range(len(chunks)):
        if len(order) >= keep:
            break

        if i not in seen:
            order.append(i)
    return [chunks[i] for i in order[:keep]], True

def embed_query(q):
    r = client.models.embed_content(
        model=EMBED_MODEL, contents=[q],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
    )
    v = np.array(r.embeddings[0].values)

    return v / np.linalg.norm(v)

def vector_search(conn, qv, n):
    return conn.execute(
        """SELECT id, 1 - (embedding <=> %s) FROM chunks
           ORDER BY embedding <=> %s LIMIT %s""", (qv, qv, n)).fetchall()

def keyword_search(conn, q, n):
    # plainto_tsquery ANDs all words; we switch to OR so partial matches still count
    return conn.execute(
        """SELECT id, ts_rank_cd(tsv, query) AS rank
           FROM chunks,
                to_tsquery('simple', replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')) AS query
           WHERE tsv @@ query
           ORDER BY rank DESC LIMIT %s""", (q, n)).fetchall()


def rrf(rank_lists, k=60):
    scores = {}
    for ranked_ids in rank_lists:
        for rank, cid in enumerate(ranked_ids, 1):
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

def retrieve(q):
    qv = embed_query(q)
    with pool.connection(timeout=10) as conn:
        vec = vector_search(conn, qv, CANDIDATES)
        kw = keyword_search(conn, q, CANDIDATES)
        fused = rrf([[cid for cid, _ in vec], [cid for cid, _ in kw]])[:RERANK_POOL]
        rows = conn.execute("SELECT id, source, page, content FROM chunks WHERE id = ANY(%s)",
                            (fused,)).fetchall()
    vec_sim = {cid: s for cid, s in vec}

    vec_rank = {cid: r for r, (cid, _) in enumerate(vec, 1)}
    kw_rank = {cid: r for r, (cid, _) in enumerate(kw, 1)}
    by_id = {r[0]: r for r in rows}
    chunks = [{
        "id": cid, "source": by_id[cid][1], "page": by_id[cid][2], "content": by_id[cid][3],
        "vector_sim": round(vec_sim.get(cid, 0), 3),
        "vector_rank": vec_rank.get(cid), "keyword_rank": kw_rank.get(cid),
    } for cid in fused]
    best_sim = max(vec_sim.values(), default=0)
    return chunks, best_sim


def is_transient(e):
    return isinstance(e, errors.ServerError) or (isinstance(e, errors.ClientError) and e.code == 429)

def generate(prompt):
    now = time.time()
    healthy = [m for m in MODELS if _down_until.get(m, 0) <= now] or MODELS   # if all are "down", try anyway
    last_err = None
    for model in healthy:
        cfg = types.GenerateContentConfig(temperature=0)
        if "lite" not in model:
            cfg.thinking_config = types.ThinkingConfig(thinking_level="low")
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
            _down_until.pop(model, None)          # success: close the breaker
            return resp, model
        except Exception as e:
            log.warning("model %s failed: %r", model, e)
            last_err = e
            if not is_transient(e):
                raise
            _down_until[model] = time.time() + COOLDOWN_S   # open the breaker for 60 s
    raise last_err

def answer(q):
    t0 = time.perf_counter()
    chunks, best_sim = retrieve(q)
    t_r = time.perf_counter()

    if best_sim < THRESHOLD:                                    # out of domain: skip rerank + LLM
        return {"answer": "I couldn't find this in the documents.", "sources": [],
                "best_vector_sim": round(best_sim, 3),
                "timings_ms": {"retrieval": round((t_r - t0) * 1000)}}

    chunks, reranked = rerank(q, chunks, TOP_K)
    t1 = time.perf_counter()

    context = "\n\n".join(f"[{i}] (source: {c['source']}, page {c['page']})\n{c['content']}"
                          for i, c in enumerate(chunks, 1))
    try:
        resp, model_used = generate(PROMPT.format(context=context, question=q))
    except Exception:
        return {
            "answer": "The AI model is busy right now. Here are the most relevant document sections:",
            "degraded": True,
            "sources": [{"ref": i, "source": c["source"], "page": c["page"],
                         "snippet": c["content"][:300]} for i, c in enumerate(chunks, 1)],
            "timings_ms": {"retrieval": round((t_r - t0) * 1000),
                           "rerank": round((t1 - t_r) * 1000)},
        }
    t2 = time.perf_counter()

    return {
        "answer": resp.text,
        "model": model_used,
        "reranked": reranked,
        "sources": [{"ref": i, "source": c["source"], "page": c["page"],
                     "vector_sim": c["vector_sim"], "vector_rank": c["vector_rank"],
                     "keyword_rank": c["keyword_rank"]} for i, c in enumerate(chunks, 1)],

        "usage": {"input_tokens": resp.usage_metadata.prompt_token_count,
                  "output_tokens": resp.usage_metadata.candidates_token_count},
        "timings_ms": {"retrieval": round((t_r - t0) * 1000),
                       "rerank": round((t1 - t_r) * 1000),
                       "generation": round((t2 - t1) * 1000)},
    }

import atexit
atexit.register(pool.close)