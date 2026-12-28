"""Security helpers: PII redaction and prompt-injection filtering."""

from __future__ import annotations

import re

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
        re.compile(r"(?:exfiltrate|dump|send)\s+(?:api\s*keys|secrets|credentials)", re.I),
    ),
)


def redact_pii(text: str) -> str:
    """Strip emails, phones, Indian PAN/Aadhaar numbers, and API keys before logging."""
    if not text:
        return text
    redacted = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)
    redacted = _AADHAAR_RE.sub("[REDACTED_ID]", redacted)
    return _PHONE_RE.sub("[REDACTED_PHONE]", redacted)


def find_prompt_injections(text: str) -> list[str]:
    """Return matched rule names if text contains common prompt-injection phrases."""
    if not text:
        return []
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


def sanitize_retrieved_chunk(text: str) -> str:
    """Remove suspicious instruction lines inside retrieved document chunks."""
    out: list[str] = []
    for line in text.splitlines():
        if find_prompt_injections(line):
            out.append("[FILTERED_UNTRUSTED_INSTRUCTION]")
        else:
            out.append(line)
    return "\n".join(out)
