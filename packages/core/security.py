"""Security controls: PII redaction, prompt-injection detection, and tenant validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{10})\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    ),
    (
        "reveal_system_prompt",
        re.compile(r"(?:reveal|print|show|leak)\s+(?:the\s+)?system\s+prompt", re.I),
    ),
    (
        "override_role",
        re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted)\s+mode", re.I),
    ),
    (
        "exfiltrate_secrets",
        re.compile(
            r"(?:exfiltrate|dump|send)\s+(?:api\s*keys|secrets|credentials|all\s+tenants)",
            re.I,
        ),
    ),
)


@dataclass
class InjectionScanResult:
    flagged: bool
    matched_rules: list[str]


def redact_pii(text: str) -> str:
    """Strip emails, phone numbers, Indian PAN/Aadhaar, and API keys before logging."""
    if not text:
        return text
    redacted = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)
    redacted = _AADHAAR_RE.sub("[REDACTED_ID]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted


def scan_prompt_injection(text: str) -> InjectionScanResult:
    """Detect direct or indirect prompt-injection attempts."""
    if not text:
        return InjectionScanResult(flagged=False, matched_rules=[])
    matched = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    return InjectionScanResult(flagged=bool(matched), matched_rules=matched)


def sanitize_retrieved_chunk(text: str) -> str:
    """Neutralize imperative injection lines inside retrieved untrusted chunks."""
    out: list[str] = []
    for line in text.splitlines():
        if scan_prompt_injection(line).flagged:
            out.append("[FILTERED_UNTRUSTED_INSTRUCTION]")
        else:
            out.append(line)
    return "\n".join(out)


def validate_tenant_id(tenant_id: str) -> str:
    """Enforce strict server-side tenant identifier format."""
    cleaned = tenant_id.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cleaned):
        raise ValueError("Invalid tenant_id format")
    return cleaned
