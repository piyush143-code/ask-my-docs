import os
import psycopg

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id           BIGSERIAL PRIMARY KEY,
            source       TEXT NOT NULL,          -- file name, for citations
            page         INT  NOT NULL,          -- page number, for citations
            chunk_index  INT  NOT NULL,
            content      TEXT NOT NULL,
            content_hash TEXT UNIQUE NOT NULL,   -- prevents duplicates
            embedding    VECTOR(768) NOT NULL
        )""")
    conn.execute("""
        CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops)""")
    conn.execute("""
        ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('english', content)) STORED""")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)")    
    print("DB ready")