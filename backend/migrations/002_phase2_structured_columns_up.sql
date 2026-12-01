-- Additive Phase 2 migration: structured normalization columns on `resume`.
-- Safe to run against a Neon branch via unpooled connection string.

ALTER TABLE resume ADD COLUMN IF NOT EXISTS years_of_experience DOUBLE PRECISION;
ALTER TABLE resume ADD COLUMN IF NOT EXISTS gpa_normalized DOUBLE PRECISION;
ALTER TABLE resume ADD COLUMN IF NOT EXISTS gpa_scale VARCHAR(16);
ALTER TABLE resume ADD COLUMN IF NOT EXISTS canonical_skills JSONB DEFAULT '[]'::jsonb;

CREATE INDEX IF NOT EXISTS ix_resume_canonical_skills_gin ON resume USING GIN (canonical_skills);
CREATE INDEX IF NOT EXISTS ix_resume_yoe ON resume (years_of_experience);
CREATE INDEX IF NOT EXISTS ix_resume_gpa_norm ON resume (gpa_normalized);
