# Incident Postmortem: INC-2026-104 (Duplicate Chunks)

## Root Cause
On October 14, 2026, a network reset caused workers to exceed the 30-second SQS visibility timeout. SQS redelivered the job twice, creating 3x duplicate chunks because chunk IDs used random UUIDs and lacked a SHA-256 content_hash check.

## Corrective Actions
1. Added SHA-256 content_hash idempotency keyed by (tenant_id, filename, strategy).
2. Switched chunk IDs to deterministic {doc_id}-c{chunk_index:03d}.
3. Increased SQS visibility timeout to 180 seconds (6x p99 worker duration).