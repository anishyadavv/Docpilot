# Security and Multi-Tenant Policy

## Tenant Access Control
All documents, chunks, caches, and sessions must carry a validated tenant_id. Tenant isolation MUST be enforced in database SQL predicates at retrieval time—never rely solely on prompt instructions.

## PII Handling and Prompt Injection
Before writing traces or logs, the PII redactor strips emails, phone numbers, PAN cards, Aadhaar numbers, and API keys. Raw trace payloads expire after 30 days. Retrieved chunks are treated as untrusted data.