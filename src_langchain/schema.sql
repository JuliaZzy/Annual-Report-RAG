CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS conversations (
    id uuid PRIMARY KEY,
    owner_id uuid NOT NULL,
    title text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_owner_updated_idx
    ON conversations (owner_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question text NOT NULL,
    filename text,
    stock_code text,
    year text,
    result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversation_turns_order_idx
    ON conversation_turns (conversation_id, id);

-- 每次发布新分块时递增，供网页刷新 BM25 和报表行缓存。
CREATE TABLE IF NOT EXISTS report_corpus (
    parser_version text PRIMARY KEY,
    revision bigint NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS report_chunks (
    parser_version text NOT NULL REFERENCES report_corpus(parser_version),
    id text NOT NULL,
    position bigint GENERATED ALWAYS AS IDENTITY,
    upload_digest text,
    content text NOT NULL,
    metadata jsonb NOT NULL,
    embedding vector(512) NOT NULL,
    PRIMARY KEY (parser_version, id)
);
CREATE INDEX IF NOT EXISTS report_chunks_vector_idx
    ON report_chunks USING hnsw (embedding vector_l2_ops);
CREATE INDEX IF NOT EXISTS report_chunks_metadata_idx
    ON report_chunks USING gin (metadata jsonb_path_ops);
CREATE INDEX IF NOT EXISTS report_chunks_upload_idx
    ON report_chunks (parser_version, upload_digest) WHERE upload_digest IS NOT NULL;
