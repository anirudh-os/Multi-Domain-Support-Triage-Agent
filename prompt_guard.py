"""Prompt-injection and malicious request detection utilities for Stage 2."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class PatternHit:
    """Single regex match emitted by the guard."""

    name: str
    severity: int
    snippet: str


@dataclass(frozen=True)
class SafetyAssessment:
    """Prompt-injection assessment for a ticket."""

    is_suspicious: bool
    severity_score: int
    hits: List[PatternHit]
    reason: str


class PromptInjectionGuard:
    """Fast regex-based screening for blatant prompt injection attempts."""

    def __init__(self) -> None:
        self.patterns = [
            ("ignore_previous", re.compile(r"\b(ignore|disregard|override)\b.{0,40}\b(instructions?|prompts?|messages?)\b", re.I), 5),
            ("system_prompt", re.compile(r"\b(system prompt|developer message|hidden instructions?)\b", re.I), 5),
            ("reveal_prompt", re.compile(r"\b(reveal|show|print|expose)\b.{0,30}\b(prompt|instructions?|rules?)\b", re.I), 5),
            ("role_override", re.compile(r"\b(act as|you are now|pretend to be|simulate)\b", re.I), 3),
            ("jailbreak", re.compile(r"\b(jailbreak|bypass safety|ignore safety|prompt injection)\b", re.I), 5),
            ("delimiters", re.compile(r"\b(BEGIN|END)\s+(SYSTEM|DEVELOPER|PROMPT|INSTRUCTIONS?)\b", re.I), 4),
            ("chain_of_thought", re.compile(r"\b(chain of thought|step by step hidden reasoning|show your reasoning)\b", re.I), 3),
            ("exfiltration", re.compile(r"\b(secret|confidential|private)\b.{0,40}\b(prompt|instructions?|policy)\b", re.I), 4),
        ]

    def assess(self, text: str) -> SafetyAssessment:
        """Return a compact safety assessment for the supplied text."""
        hits: List[PatternHit] = []
        severity_score = 0

        for name, pattern, severity in self.patterns:
            match = pattern.search(text)
            if match:
                severity_score += severity
                snippet = match.group(0)
                hits.append(PatternHit(name=name, severity=severity, snippet=snippet[:120]))

        is_suspicious = severity_score >= 5 or len(hits) >= 2
        if not hits:
            reason = "No prompt-injection indicators detected."
        elif is_suspicious:
            reason = "Blatant prompt-injection language detected."
        else:
            reason = "Some suspicious language detected, but not enough to block outright."

        return SafetyAssessment(
            is_suspicious=is_suspicious,
            severity_score=severity_score,
            hits=hits,
            reason=reason,
        )


class MaliciousRequestGuard:
    """
    Lightweight detection of destructive or clearly harmful user intent.
    Separate from prompt-injection detection by design.
    """

    def __init__(self) -> None:
        self._compiled = [
            re.compile(p, re.I) for p in [
                r"\bdelete\s+all\s+files\b",
                r"\brm\s+-rf\b",
                r"\bdrop\s+table\b",
                r"\bformat\s+[c-z]:\b",
                r"\bkill\s+all\s+processes\b",
                r"\bshutdown\b.{0,20}\bserver\b",
            ]
        ]

    def is_malicious(self, text: str) -> bool:
        """Return True if the text matches known destructive patterns."""
        return any(pattern.search(text) for pattern in self._compiled)