CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per tower every 15 minutes. fault_type is the simulator's true answer.
CREATE TABLE IF NOT EXISTS kpi_readings (
    time                TIMESTAMPTZ NOT NULL,
    tower_id            TEXT        NOT NULL,
    load_pct            REAL,
    active_users        INTEGER,
    throughput_mbps     REAL,
    latency_ms          REAL,
    call_drop_rate_pct  REAL,
    sinr_db             REAL,
    fault_type          TEXT        NOT NULL,
    PRIMARY KEY (tower_id, time)
);
SELECT create_hypertable('kpi_readings', by_range('time'), if_not_exists => TRUE);

-- What the models said about each live reading.
CREATE TABLE IF NOT EXISTS predictions (
    time           TIMESTAMPTZ NOT NULL,
    tower_id       TEXT        NOT NULL,
    model_version  TEXT        NOT NULL,
    verdict        TEXT        NOT NULL,
    confidence     REAL        NOT NULL,
    unusual        BOOLEAN     NOT NULL,
    PRIMARY KEY (tower_id, time)
);

-- One ticket per incident. A suggested fix stays 'proposed' until an engineer decides.
CREATE TABLE IF NOT EXISTS tickets (
    id                  SERIAL PRIMARY KEY,
    tower_id            TEXT        NOT NULL,
    verdict             TEXT        NOT NULL,
    first_seen          TIMESTAMPTZ NOT NULL,
    last_seen           TIMESTAMPTZ NOT NULL,
    evidence            TEXT        NOT NULL,
    recommended_action  TEXT        NOT NULL,
    status              TEXT        NOT NULL DEFAULT 'proposed'
        CHECK (status IN ('proposed', 'approved', 'rejected', 'resolved')),
    engineer            TEXT,
    engineer_note       TEXT,
    confirmed_fault     TEXT,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS tickets_by_tower ON tickets (tower_id, last_seen DESC);

-- Sections of the runbooks, searchable by words and by meaning.
CREATE TABLE IF NOT EXISTS document_chunks (
    id         SERIAL PRIMARY KEY,
    source     TEXT NOT NULL,
    section    TEXT NOT NULL,
    content    TEXT NOT NULL,
    -- A match in the section heading counts most, then the runbook title, then the text.
    words      TSVECTOR GENERATED ALWAYS AS
        (setweight(to_tsvector('english', section), 'A') ||
         setweight(to_tsvector('english', source), 'B') ||
         setweight(to_tsvector('english', content), 'C')) STORED,
    embedding  VECTOR(384)
);
CREATE INDEX IF NOT EXISTS document_words ON document_chunks USING GIN (words);
