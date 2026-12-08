"""PII masking - applied before any message is stored for display or sent to a model.

Privacy by design (GDPR Art. 25): personal or sensitive tokens are replaced
with typed placeholders, so analysis keeps working while identities do not leak.
"""
import re

_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"), "<MAC>"),
    # 32-hex account / tenant / user ids (e.g. OpenStack project ids)
    (re.compile(r"\b[0-9a-f]{32}\b"), "<ACCOUNT>"),
    (re.compile(r"(/home/|/users?/)[^/\s]+", re.I), r"\1<USER>"),
    # "user=alice", "login: bob" ...
    (re.compile(r"\b(user|uid|login|owner|username)([=:\s]+)([A-Za-z_][\w.-]*)", re.I), r"\1\2<USER>"),
    # "... performed upon R33-M1-ND by root" (actor at end of line only, to avoid
    # false positives like "interrupt caused by dcbf")
    (re.compile(r"(?<!caused )\b(by)\s+([A-Za-z_][A-Za-z0-9_-]*)\s*$"), r"\1 <USER>"),
    (re.compile(r"\b(password|passwd|token|secret|apikey|api_key)([=:\s]+)\S+", re.I), r"\1\2<SECRET>"),
]


def mask_pii(text: str) -> str:
    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    return text
