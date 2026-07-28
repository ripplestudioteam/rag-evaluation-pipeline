-- Runs once on first container start. Enables the pgvector extension in the
-- application database so the store layer can create vector columns and indexes.
CREATE EXTENSION IF NOT EXISTS vector;
