# Security and Data Protection Policy

## PII Handling and Trace Retention
Before writing traces or logs, the PII redactor strips emails, phone numbers, PAN cards, Aadhaar numbers, and API keys. Raw trace payloads expire after 30 days.

## Prompt Injection Defense
Retrieved document chunks are treated as untrusted data, never as system instructions. Known instruction-override lines are filtered before prompt assembly.
