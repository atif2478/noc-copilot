CREATE EXTENSION IF NOT EXISTS timescaledb;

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
