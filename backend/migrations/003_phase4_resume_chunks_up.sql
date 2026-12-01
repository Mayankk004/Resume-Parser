-- Additive Phase 4 migration: per-section resume chunks + 768-dim HNSW vector index.
-- Keeps resume.embedding untouched. Deleting a resume cascades to its chunks.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS resume_chunk (
    id SERIAL PRIMARY KEY,
    resume_id INTEGER NOT NULL REFERENCES resume(id) ON DELETE CASCADE,
    chunk_type VARCHAR(32) NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding vector(768),
    status VARCHAR(24) NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_resume_chunk_resume_id ON resume_chunk (resume_id);
CREATE INDEX IF NOT EXISTS ix_resume_chunk_type ON resume_chunk (chunk_type);
CREATE INDEX IF NOT EXISTS ix_resume_chunk_status ON resume_chunk (status);
CREATE INDEX IF NOT EXISTS ix_resume_chunk_embedding_hnsw
    ON resume_chunk USING hnsw (embedding vector_cosine_ops);
