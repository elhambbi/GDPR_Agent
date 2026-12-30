-- Enable PostgreSQL's pgvector extension to store and query embeddings (runs on first database initialization).
CREATE EXTENSION IF NOT EXISTS vector;
