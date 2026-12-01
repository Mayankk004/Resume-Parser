-- Rollback Phase 2 additive columns and indexes on `resume`.

DROP INDEX IF EXISTS ix_resume_gpa_norm;
DROP INDEX IF EXISTS ix_resume_yoe;
DROP INDEX IF EXISTS ix_resume_canonical_skills_gin;

ALTER TABLE resume DROP COLUMN IF EXISTS canonical_skills;
ALTER TABLE resume DROP COLUMN IF EXISTS gpa_scale;
ALTER TABLE resume DROP COLUMN IF EXISTS gpa_normalized;
ALTER TABLE resume DROP COLUMN IF EXISTS years_of_experience;
