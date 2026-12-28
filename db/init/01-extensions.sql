-- Runs once, on the Postgres container's first boot (docker-entrypoint-initdb.d).
CREATE EXTENSION IF NOT EXISTS vector;
