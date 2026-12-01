-- Rollback Phase 4 resume_chunk table and indexes (leaves resume table untouched).

DROP INDEX IF EXISTS ix_resume_chunk_embedding_hnsw;
DROP INDEX IF EXISTS ix_resume_chunk_status;
DROP INDEX IF EXISTS ix_resume_chunk_type;
DROP INDEX IF EXISTS ix_resume_chunk_resume_id;
DROP TABLE IF EXISTS resume_chunk;
