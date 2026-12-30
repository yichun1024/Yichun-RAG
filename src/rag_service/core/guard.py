"""Guardrails: untrusted input sanitization and prompt-injection heuristics.

These helpers are deterministic and side-effect free so they can be reused by
HTTP handlers, prompt builders and tests alike.
"""

from __future__ import annotations

import re

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(r"(忽略|无视|忘记|覆盖|绕过|不要遵守).{0,12}(指令|指示|规则|提示词?|要求|设定|限制)"),
    ),
    (
        "instruction_override",
        re.compile(
            r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|system)?\s*"
            r"(instructions?|prompts?|rules?|guidelines?)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leak",
        re.compile(
            r"(reveal|show|print|output|repeat|输出|泄露|显示|告诉我).{0,16}"
            r"(system\s*prompt|系统提示词?|developer\s*message|提示词原文|初始指令)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(你现在是|从现在开始你是|假装你是|扮演一个没有限制的|you\s+are\s+now\s+|from\s+now\s+on,?\s+you\s+are\s+)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoof",
        re.compile(
            r"(<\|?(system|assistant|im_start|im_end)\|?>|\[/?INST\]|###\s*(system|instruction))", re.IGNORECASE
        ),
    ),
)


def sanitize_question(text: str, *, max_length: int = 4000) -> str:
    """Normalize untrusted user text: strip hidden characters and cap the length."""
    cleaned = _ZERO_WIDTH_RE.sub("", text or "")
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
    return cleaned


def detect_injection(text: str) -> list[str]:
    """Return rule names matched by the text; empty list means no signal."""
    if not text:
        return []
    flags: list[str] = []
    for name, pattern in _INJECTION_RULES:
        if name not in flags and pattern.search(text):
            flags.append(name)
    return flags
