# Production Engineering Runbook

## Error Code ERR-429-BEDROCK: Model Throttling
When inference returns HTTP 429 or ThrottlingException (ERR-429-BEDROCK), workers apply full-jitter exponential backoff starting at 500 ms up to 8,000 ms for at most 3 attempts.

## Error Code ERR-503-INDEX: Vector Index Unreachable
If the vector backend times out after 2,000 ms (ERR-503-INDEX), fail over to BM25-only lexical retrieval rather than returning HTTP 500.

## Dead-Letter Queue (DLQ) Replay
Documents failing parsing or embedding 3 consecutive times move to docpilot-ingest-dlq. Fix malformed input and replay with `python -m packages.ingestion.replay --job-id <id>`.