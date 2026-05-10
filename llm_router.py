"""Provider-agnostic LLM fallback router for JSON-only support responses."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

import config as cfg

try:
    from anthropic import Anthropic
except ImportError:  # pragma: no cover
    Anthropic = None

try:
    from google import genai as genai
except ImportError:  # pragma: no cover
    genai = None


@dataclass(frozen=True)
class LLMBackendSpec:
    provider: str
    model: str
    api_key_env: str
    api_key_value: Optional[str] = None


class LLMRouter:
    """Try multiple model backends in order until one returns valid JSON."""

    def __init__(self, specs: Optional[List[LLMBackendSpec]] = None):
        self.specs = specs or self._load_default_specs()
        self.api_call_count = 0
        self._provider_cursors: Dict[tuple[str, str], int] = {}

    @staticmethod
    def _split_env_values(raw: str) -> List[str]:
        return [value.strip() for value in re.split(r"[;,\n]+", raw) if value.strip()]

    def _make_key_specs(self, provider: str, model: str, primary_env: str, multi_env: str) -> List[LLMBackendSpec]:
        multi_raw = os.getenv(multi_env, "").strip()
        if multi_raw:
            keys = self._split_env_values(multi_raw)
            if keys:
                return [
                    LLMBackendSpec(provider, model, f"{multi_env}[{idx}]", api_key_value=key)
                    for idx, key in enumerate(keys)
                ]

        single_key = os.getenv(primary_env, "").strip()
        if single_key:
            return [LLMBackendSpec(provider, model, primary_env)]

        return []

    def _rotate_specs(self, specs: List[LLMBackendSpec]) -> List[LLMBackendSpec]:
        if not specs:
            return specs

        grouped: List[List[LLMBackendSpec]] = []
        current_group: List[LLMBackendSpec] = []
        current_key: Optional[tuple[str, str]] = None

        for spec in specs:
            group_key = (spec.provider, spec.model)
            if current_key is None or group_key == current_key:
                current_group.append(spec)
                current_key = group_key
                continue

            grouped.append(current_group)
            current_group = [spec]
            current_key = group_key

        if current_group:
            grouped.append(current_group)

        rotated: List[LLMBackendSpec] = []
        for group in grouped:
            group_key = (group[0].provider, group[0].model)
            cursor = self._provider_cursors.get(group_key, 0) % len(group)
            rotated.extend(group[cursor:] + group[:cursor])

        return rotated

    def _advance_cursor(self, spec: LLMBackendSpec) -> None:
        group_key = (spec.provider, spec.model)
        count = sum(1 for item in self.specs if (item.provider, item.model) == group_key)
        if count <= 1:
            return
        current = self._provider_cursors.get(group_key, 0)
        self._provider_cursors[group_key] = (current + 1) % count

    @staticmethod
    def _get_api_key(spec: LLMBackendSpec) -> Optional[str]:
        if spec.api_key_value is not None:
            return spec.api_key_value
        return os.getenv(spec.api_key_env)

    def _load_default_specs(self) -> List[LLMBackendSpec]:
        raw = os.getenv("LLM_BACKEND_SPECS", "").strip()
        if raw:
            return self._parse_specs(raw)
        specs: List[LLMBackendSpec] = []

        # Prefer Gemini if configured (use GEMINI_MODEL env or fall back to LLM_MODEL)
        gemini_model = os.getenv(
            "GEMINI_MODEL",
            os.getenv("LLM_MODEL", getattr(cfg, "LLM_MODEL", "gemini-2.0-flash")),
        )
        specs.extend(self._make_key_specs("gemini", gemini_model, "GEMINI_API_KEY", "GEMINI_API_KEYS"))

        anthropic_model = os.getenv(
            "ANTHROPIC_MODEL",
            os.getenv("LLM_MODEL", "claude-3-5-sonnet-latest"),
        )
        specs.extend(self._make_key_specs("anthropic", anthropic_model, "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEYS"))

        if specs:
            logger.info("LLM router configured with %d key-backed backend(s)", len(specs))

        return specs

    @staticmethod
    def _parse_specs(raw: str) -> List[LLMBackendSpec]:
        specs: List[LLMBackendSpec] = []
        for chunk in raw.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = [part.strip() for part in chunk.split(":")]
            if len(parts) != 3:
                continue
            specs.append(LLMBackendSpec(parts[0], parts[1], parts[2]))
        return specs

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.S)
            if not match:
                raise
            return json.loads(match.group(0))

    @staticmethod
    def _is_fallbackable_error(error: Exception) -> bool:
        message = str(error).lower()
        return any(
            token in message
            for token in [
                "rate limit",
                "quota",
                "resource exhausted",
                "429",
                "too many requests",
                "permission denied",
                "unauthorized",
                "temporarily unavailable",
                "service unavailable",
            ]
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> Optional[Dict[str, Any]]:
        """Return parsed JSON from the first backend that succeeds."""
        ordered_specs = self._rotate_specs(self.specs)
        logger.info("LLM generation started. Specs count: %d", len(ordered_specs))
        logger.info("**REQUEST_COUNTER_STATE** API calls before this generate_json: %d", self.api_call_count)
        last_error: Optional[Exception] = None
        for spec in ordered_specs:
            logger.info("Attempting LLM backend: provider=%s, model=%s, has_key=%s", 
                       spec.provider, spec.model, bool(self._get_api_key(spec)))
            try:
                if spec.provider.lower() == "anthropic" and Anthropic is not None:
                    logger.info("Using Anthropic backend")
                    api_key = self._get_api_key(spec)
                    if not api_key:
                        logger.warning("Anthropic API key not found")
                        continue
                    client = Anthropic(api_key=api_key)
                    message = client.messages.create(
                        model=spec.model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                    )
                    content = "".join(block.text for block in message.content if hasattr(block, "text"))
                    logger.info("Anthropic response received, extracting JSON")
                    return self._extract_json(content)

                if spec.provider.lower() == "gemini" and genai is not None:
                    logger.info("Using Gemini backend")
                    api_key = self._get_api_key(spec)
                    if not api_key:
                        logger.warning("Gemini API key not found")
                        continue
                    logger.info("**BEFORE_CLIENT_INIT** About to initialize Gemini client")
                    client = genai.Client(api_key=api_key)
                    logger.info("**AFTER_CLIENT_INIT** Client initialized successfully")
                    logger.info("=" * 80)
                    logger.info("GEMINI API CALL DETAILS")
                    logger.info("=" * 80)
                    logger.info("Model: %s", spec.model)
                    logger.info("Max tokens: %d, Temperature: %f", max_tokens, temperature)
                    logger.info("\nSYSTEM PROMPT (full content):\n%s\n", system_prompt)
                    logger.info("\nUSER PROMPT (full content):\n%s\n", user_prompt)
                    logger.info("=" * 80)
                    logger.info("Making API call...")
                    # Retry loop for Gemini calls
                    max_retries = getattr(cfg, "LLM_MAX_RETRIES", 3)
                    wait_seconds = getattr(cfg, "LLM_RETRY_WAIT_SECONDS", 60)
                    cooldown_seconds = getattr(cfg, "LLM_RETRY_COOLDOWN_SECONDS", 120)
                    retry_gemini = True
                    cooldown_retried = False
                    while retry_gemini:
                        for attempt in range(1, max_retries + 1):
                            logger.info("**ABOUT_TO_CALL_GEMINI** Attempt %d/%d; API call count before: %d", attempt, max_retries, self.api_call_count)
                            try:
                                response = client.models.generate_content(
                                    model=spec.model,
                                    contents=user_prompt,
                                    config={
                                        "system_instruction": system_prompt,
                                        "temperature": temperature,
                                        "max_output_tokens": max_tokens,
                                        "response_mime_type": "application/json",
                                    }
                                )
                                self.api_call_count += 1
                                text = getattr(response, "text", "") or ""
                                if not text:
                                    raise RuntimeError("Gemini response contained no text")
                                # With response_mime_type=json, text IS valid JSON already
                                return json.loads(text)
                            except json.JSONDecodeError as e:
                                logger.warning("Failed to extract JSON from Gemini response: %s", e)
                                last_error = e
                                # Do not retry JSON parse errors across attempts; fail fast
                                retry_gemini = False
                                break
                            except Exception as e:
                                last_error = e
                                self.api_call_count += 1
                                logger.error("Gemini call raised exception on attempt %d: %s", attempt, str(e)[:500])
                                logger.error("Exception type: %s", type(e).__name__)
                                if attempt < max_retries:
                                    logger.info("Waiting %s seconds before retrying Gemini (attempt %d/%d)", wait_seconds, attempt + 1, max_retries)
                                    time.sleep(wait_seconds)
                                    continue

                                if not cooldown_retried:
                                    logger.warning(
                                        "Gemini failed %d consecutive times; waiting %s seconds before retrying again",
                                        max_retries,
                                        cooldown_seconds,
                                    )
                                    time.sleep(cooldown_seconds)
                                    logger.info("Retrying Gemini after cooldown")
                                    cooldown_retried = True
                                    break

                                logger.error(
                                    "Gemini failed %d consecutive times even after cooldown; falling back to deterministic mode",
                                    max_retries,
                                )
                                retry_gemini = False
                                break

                    if not retry_gemini:
                        continue
                
                logger.warning("Backend %s skipped: genai unavailable or unknown provider", spec.provider)
            except Exception as exc:
                last_error = exc
                if not self._is_fallbackable_error(exc):
                    logger.warning("LLM backend %s failed: %s", spec.provider, exc)
                    continue
                logger.warning("LLM backend %s exhausted or unavailable: %s", spec.provider, exc)
                continue

        if last_error:
            logger.info("**GENERATE_JSON_EXITING** Total API calls made in this call: %d. Error: %s", self.api_call_count, str(last_error)[:200])
            logger.info("Falling back to deterministic mode after backend failures: %s", last_error)
        return None
