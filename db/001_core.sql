-- PostgreSQL draft for the storage module. Application roles should have SELECT/INSERT only.
BEGIN;
CREATE SCHEMA IF NOT EXISTS analysis_data;
CREATE TABLE analysis_data.feature_schema (
  version text PRIMARY KEY, definition jsonb NOT NULL
);
CREATE TABLE analysis_data.model_bundle (
  version text PRIMARY KEY,
  schema_version text NOT NULL REFERENCES analysis_data.feature_schema,
  created_at timestamptz NOT NULL,
  bundle_sha256 char(64) NOT NULL,
  threshold double precision NOT NULL CHECK (threshold >= 0 AND threshold < 'Infinity'::float8),
  reference_profile_id text NOT NULL,
  metadata jsonb NOT NULL
);
CREATE TABLE analysis_data.feature_window (
  window_id uuid PRIMARY KEY, session_id uuid NOT NULL, source_id text NOT NULL,
  start_at timestamptz NOT NULL, end_at timestamptz NOT NULL,
  -- Input version may be unknown on rejected windows.
  input_schema text NOT NULL, payload jsonb NOT NULL
);
CREATE TABLE analysis_data.analysis (
  analysis_id uuid PRIMARY KEY,
  window_id uuid NOT NULL REFERENCES analysis_data.feature_window,
  model_version text REFERENCES analysis_data.model_bundle,
  decided_at timestamptz NOT NULL,
  status text NOT NULL CHECK(status IN ('normal','anomalous','unevaluated')),
  anomaly_score double precision, threshold double precision, error text,
  result jsonb NOT NULL,
  CHECK (
    (status='unevaluated' AND error IS NOT NULL AND anomaly_score IS NULL AND threshold IS NULL)
    OR (status IN ('normal','anomalous') AND model_version IS NOT NULL
      AND anomaly_score IS NOT NULL AND threshold IS NOT NULL
      AND anomaly_score >= 0 AND anomaly_score < 'Infinity'::float8
      AND threshold >= 0 AND threshold < 'Infinity'::float8
      AND ((anomaly_score > threshold) = (status='anomalous')))
  )
);
CREATE INDEX ON analysis_data.analysis(window_id,decided_at);
CREATE INDEX ON analysis_data.analysis(status,decided_at DESC);
COMMIT;
