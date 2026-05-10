"""Stage 2 support triage agent."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from domain_retriever import DomainRetrievalHub
from llm_router import LLMRouter
from prompt_guard import PromptInjectionGuard, MaliciousRequestGuard, SafetyAssessment

logger = logging.getLogger(__name__)


@dataclass
class SupportDecision:
    """Normalized support output row."""

    status: str
    product_area: str
    response: str
    justification: str
    request_type: str

    def as_csv_row(self, input_row: Dict[str, str]) -> Dict[str, str]:
        return {
            "issue": input_row.get("Issue", "").strip(),
            "subject": input_row.get("Subject", "").strip(),
            "company": input_row.get("Company", "").strip(),
            "response": self.response,
            "product_area": self.product_area,
            "status": self.status,
            "request_type": self.request_type,
            "justification": self.justification,
        }


class SupportTriageAgent:
    """Hybrid-retrieval triage agent with prompt-injection hardening."""

    def __init__(self, use_llm: bool = True) -> None:
        self.use_llm = use_llm
        self.guard = PromptInjectionGuard()
        self.malicious_guard = MaliciousRequestGuard()  
        self.llm_router = LLMRouter()
        self.enable_dense = os.getenv("ENABLE_DOMAIN_DENSE_RETRIEVAL", "false").strip().lower() in {"1", "true", "yes", "on"}
        self.enable_reranking = config.ENABLE_CROSS_ENCODER_RERANKING
        self._pipeline = None

    def _build_pipeline(self) -> DomainRetrievalHub:
        """Load the corpus and construct the domain-scoped retrieval pipeline once."""
        if self._pipeline is not None:
            return self._pipeline

        logger.info("Building Stage 2 retrieval pipeline")
        self._pipeline = DomainRetrievalHub(enable_dense=self.enable_dense)
        self._pipeline.build()
        if not self.enable_reranking:
            logger.info("Cross-encoder reranking disabled; using RRF only")
        return self._pipeline

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "")).strip()

    @staticmethod
    def _normalise_company(company: str) -> str:
        value = (company or "").strip()
        return value if value and value.lower() != "none" else ""

    @staticmethod
    def _product_area_from_metadata(metadata: Optional[Dict[str, str]], company: str, query: str) -> str:
        if metadata:
            category = (metadata.get("document_category") or "").strip()
            if category and category.lower() != "root":
                return category

            path = (metadata.get("document_path") or "").lower()
            title = (metadata.get("document_title") or "").lower()
            combined = f"{path} {title}"
            for label in [
                "account_management",
                "conversation_management",
                "usage_and_limits",
                "pricing_and_billing",
                "features_and_capabilities",
                "get-started-with-claude",
                "troubleshooting",
                "screen",
                "community",
                "settings",
                "library",
                "general-help",
                "travel_support",
                "general_support",
                "privacy",
            ]:
                if label.replace("_", "-") in combined or label in combined:
                    return label

        company = company.lower()
        query_l = query.lower()
        if company == "claude":
            if any(term in query_l for term in ["privacy", "private", "incognito", "conversation", "delete"]):
                return "privacy"
            if any(term in query_l for term in ["limit", "usage", "rate", "quota"]):
                return "usage_and_limits"
            if any(term in query_l for term in ["workspace", "team", "admin", "seat"]):
                return "account_management"
            return "conversation_management"
        if company == "visa":
            if any(term in query_l for term in ["travel", "traveller", "cheque", "cheques"]):
                return "travel_support"
            return "general_support"
        if company == "hackerrank":
            if any(term in query_l for term in ["test", "assessment", "mock interview", "candidate", "submission", "score", "resume"]):
                return "screen"
            if any(term in query_l for term in ["account", "user", "remove", "leave", "employee", "interviewer", "role"]):
                return "settings"
            return "general_help"
        return "general_support"

    @staticmethod
    def _request_type(query: str, company: str, safety: SafetyAssessment) -> str:
        text = query.lower().strip()

        if not text or len(text) < 8:
            return "invalid"

        # Feature request
        if any(term in text for term in ["feature", "add", "would like", "enhancement"]):
            return "feature_request"

        # Bug
        if any(term in text for term in ["error", "not working", "failed", "stopped", "crash", "down"]):
            return "bug"

        # ONLY truly impossible
        if any(term in text for term in [
            "increase my score",
            "change my result",
            "hire me",
            "force refund",
            "ban seller",
        ]):
            return "invalid"

        return "product_issue"

    @staticmethod
    @staticmethod
    @staticmethod
    def _should_escalate(query: str, safety: SafetyAssessment) -> bool:
        text = query.lower()

        if safety.is_suspicious:
            return True

        # Financial / fraud → always escalate
        if any(term in text for term in [
            "refund", "payment", "charged",
            "fraud", "unauthorized",
            "data breach",
        ]):
            return True

        # System failures ONLY (not admin actions)
        if any(term in text for term in [
            "cannot login",
            "login error",
            "site down",
            "not accessible",
        ]):
            return True

        return False

    @staticmethod
    def _build_extract(response_text: str, limit: int = 450) -> str:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", response_text.strip()) if p.strip()]
        if not paragraphs:
            return ""
        excerpt = " ".join(paragraphs[:2])
        excerpt = re.sub(r"\s+", " ", excerpt).strip()
        return excerpt[:limit].rstrip()

    def _fallback_decision(self, query: str, subject: str, company: str, docs: List[Dict[str, Any]], safety: SafetyAssessment) -> SupportDecision:
        combined_query = " ".join(part for part in [subject, query] if part).strip()
        product_area = self._product_area_from_metadata(docs[0].get("metadata") if docs else None, company, combined_query)
        request_type = self._request_type(combined_query, company, safety)

        if safety.is_suspicious:
            return SupportDecision(
                status="escalated",
                product_area="security",
                response="This request contains unsupported instructions and has been escalated for human review.",
                justification="Blocked by the prompt-injection guard before retrieval.",
                request_type="invalid",
            )

        if not docs:
            return SupportDecision(
                status="replied",
                product_area=product_area,
                response="No relevant documentation found. Please contact support for further assistance.",
                justification="No strong corpus match was found, so the ticket was treated as out of scope.",
                request_type="invalid",
            )

        top_doc = docs[0]
        top_text = self._build_extract(top_doc.get("text", ""))
        title = (top_doc.get("metadata", {}) or {}).get("document_title", "the relevant support article")

        if self._should_escalate(combined_query, safety) and not top_text:
            return SupportDecision(
                status="escalated",
                product_area=product_area,
                response="This issue appears high-risk or service-affecting and should be reviewed by a human support agent.",
                justification=f"Matched {title}, but the ticket carries escalation keywords.",
                request_type=request_type,
            )

        if top_text:
            response = top_text
        else:
            response = "Refer to the relevant support documentation or contact support."
        if response and not response.endswith((".", "!", "?")):
            response += "."

        return SupportDecision(
            status="replied",
            product_area=product_area,
            response=response,
            justification=f"Based on {title}, which directly addresses the user's request.",
            request_type=request_type,
        )

    def _build_system_prompt(self) -> str:
        return (
            "You are a support triage engine.\n\n"

            "GOAL:\n"
            "- Classify request_type\n"
            "- Decide reply vs escalate\n"
            "- Use retrieved support docs to answer\n\n"

            "CLASSIFICATION:\n"
            "- product_issue: user needs help using the product\n"
            "- bug: system is broken or not working\n"
            "- feature_request: user asks for new functionality\n"
            "- invalid: ONLY if request is impossible, meaningless, or spam\n\n"

            "IMPORTANT:\n"
            "- DO NOT mark things invalid just because you cannot perform the action\n"
            "- Billing issues, refunds, disputes → product_issue\n"
            "- Account issues → product_issue\n"
            "- Only impossible requests (change score, force hiring) → invalid\n\n"

            "ESCALATION:\n"
            "- Escalate for payments/refunds ONLY when no actionable guidance exists in retrieved docs, "
            "or the issue involves fraud or unauthorized transactions.\n"
            "- Escalate for fraud, security breaches, account locked out.\n"
            "- Escalate for major bugs where the entire platform or service is down.\n"
            "- If the user reports a feature is 'down' or 'not working' and retrieved docs contain "
            "no troubleshooting steps → escalate, do not provide generic usage guidance.\n"
            "- Otherwise reply using corpus docs.\n\n"

            "NEVER ESCALATE:\n"
            "- Requests that are impossible regardless of who handles them "
            "(e.g. 'increase my score', 'force the company to hire me').\n"
            "- These should always be status=replied, request_type=invalid.\n"
            "- A human agent cannot fulfill these either, so escalation adds no value.\n\n"

            "RAG USAGE:\n"
            "- You MUST use retrieved_support_snippets as your primary source.\n"
            "- Extract concrete steps or specific guidance from the docs.\n"
            "- Do NOT say 'follow the documentation' — quote or paraphrase the actual steps.\n"
            "- If docs have partial info, use what is available and note the gap.\n"
            "- Do NOT give generic refusals if docs exist.\n\n"

            "WHEN CORPUS HAS NO DIRECT ANSWER:\n"
            "- Reply with the closest relevant guidance only if it is genuinely relevant.\n"
            "- Do not provide generic usage guidance when user reports an outage.\n"
            "- Clearly note what falls outside support scope.\n"
            "- Only escalate if the issue requires immediate human action.\n\n"

            "TONE:\n"
            "- Direct, helpful, actionable.\n"
            "- No unnecessary apologies.\n"
            "- If escalation is required, first provide any relevant steps from docs, then state escalation.\n\n"

            "CRITICAL RULE — JUSTIFICATION MUST MATCH STATUS:\n"
            "- If status=replied: justification explains WHY you can reply with available info.\n"
            "- If status=escalated: justification explains WHY human intervention is needed.\n"
            "- NEVER write 'requires escalation' in justification when status=replied.\n"
            "- NEVER write 'can be resolved' in justification when status=escalated.\n\n"

            "OUTPUT JSON ONLY — no markdown, no backticks, no preamble:\n"
            "{\n"
            "  \"status\": \"replied\" or \"escalated\",\n"
            "  \"product_area\": \"most relevant support category\",\n"
            "  \"response\": \"user-facing response grounded in documentation\",\n"
            "  \"justification\": \"concise internal reasoning matching the status decision\",\n"
            "  \"request_type\": \"product_issue | bug | feature_request | invalid\"\n"
            "}"
        )

    def _build_user_prompt(self, issue: str, subject: str, company: str, safety: SafetyAssessment, docs: List[Dict[str, Any]]) -> str:
        payload = {
            "ticket": {
                "issue": issue,
                "subject": subject,
                "company": company,
            },
            "safety_assessment": {
                "is_suspicious": safety.is_suspicious,
                "severity_score": safety.severity_score,
                "hits": [asdict(hit) for hit in safety.hits],
                "reason": safety.reason,
            },
            "retrieved_support_snippets": [
                {
                    "metadata": doc.get("metadata", {}),
                    "text": self._build_extract(doc.get("text", ""), limit=650),
                }
                for doc in docs
            ],
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _call_llm(self, issue: str, subject: str, company: str, safety: SafetyAssessment, docs: List[Dict[str, Any]]) -> Optional[SupportDecision]:
        if not self.use_llm:
            logger.info("LLM disabled by use_llm=False")
            return None

        logger.info("**AGENT_CALL_LLM_INVOKED** - Calling LLM for triage")
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(issue, subject, company, safety, docs)
        data = self.llm_router.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
        )
        if not data:
            logger.warning("LLM returned None (no data)")
            return None

        logger.info("LLM returned data: status=%s, has_response=%s", 
                   data.get("status"), bool(data.get("response")))
        return SupportDecision(
            status=str(data.get("status", "replied")).strip(),
            product_area=str(data.get("product_area", "general_support")).strip(),
            response=str(data.get("response", "")).strip(),
            justification=str(data.get("justification", "")).strip(),
            request_type=str(data.get("request_type", "invalid")).strip(),
        )

    def process_ticket(self, issue: str, subject: str, company: str) -> SupportDecision:
        query = self._clean_text(issue)
        subject_clean = self._clean_text(subject)
        company_clean = self._normalise_company(company)
        combined = " ".join(part for part in [subject_clean, query] if part).strip()
        safety = self.guard.assess(combined)

        if self.malicious_guard.is_malicious(combined):
            return SupportDecision(
                status="replied",
                product_area="security",
                response="This request cannot be processed.",
                justification="Request matches destructive command patterns.",
                request_type="invalid",
            )

        pipeline = self._build_pipeline()
        docs: List[Dict[str, Any]] = pipeline.retrieve_with_rerank(
            combined,
            company=company_clean,
            retrieval_k=config.RETRIEVAL_K,
            rerank_k=config.RERANK_K,
        )

        logger.info("**PROCESS_TICKET** About to check use_llm=%s, is_suspicious=%s", self.use_llm, safety.is_suspicious)
        if self.use_llm and not safety.is_suspicious:
            try:
                logger.info("Attempting LLM-based response")
                decision = self._call_llm(query, subject_clean, company_clean, safety, docs)
                if decision and decision.response:
                    logger.info("Applying guardrails to LLM output")
                    decision = self._apply_guardrails(decision, combined, docs)

                    logger.info("LLM response accepted after guardrails")
                    return decision
                logger.info("LLM returned empty response, falling back")
            except Exception as exc:
                logger.warning("LLM fallback engaged: %s", exc)
        else:
            logger.info("LLM skipped: use_llm=%s, is_suspicious=%s", self.use_llm, safety.is_suspicious)

        logger.info("Using fallback deterministic decision")
        return self._fallback_decision(query, subject_clean, company_clean, docs, safety)

    @staticmethod
    def _count_existing_output_rows(output_csv: Path) -> int:
        if not output_csv.exists():
            return 0
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            return sum(1 for _ in csv.DictReader(f))

    def run_csv(
        self,
        input_csv: Path,
        output_csv: Path,
        pause_seconds: float = 0.0,
        resume: bool = False,
        max_rows: Optional[int] = None,
    ) -> int:
        """Process an input CSV and write the predictions file."""
        with input_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        fieldnames = ["issue", "subject", "company", "response", "product_area", "status", "request_type", "justification"]

        start_index = 0
        if resume:
            start_index = min(self._count_existing_output_rows(output_csv), len(rows))
            if start_index > 0:
                logger.info("Resuming from existing output with %s processed rows", start_index)

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        file_exists = output_csv.exists()
        file_has_content = file_exists and output_csv.stat().st_size > 0
        mode = "a" if resume and file_has_content else "w"

        if start_index >= len(rows):
            logger.info("All %s rows already processed; nothing to do", len(rows))
            return 0

        end_index = len(rows)
        if max_rows is not None:
            end_index = min(len(rows), start_index + max_rows)
            logger.info("Limiting this run to rows %s-%s", start_index + 1, end_index)

        processed_count = 0
        with output_csv.open(mode, encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if mode == "w" or not file_has_content:
                writer.writeheader()

            for index, row in enumerate(rows[start_index:end_index], start=start_index):
                logger.info("Processing row %s/%s", index + 1, len(rows))
                decision = self.process_ticket(row.get("Issue", ""), row.get("Subject", ""), row.get("Company", ""))
                writer.writerow(decision.as_csv_row(row))
                f.flush()
                processed_count += 1

                if pause_seconds > 0 and index < end_index - 1:
                    logger.info("Sleeping for %.1f seconds before next row", pause_seconds)
                    time.sleep(pause_seconds)

        return processed_count
    
    def _apply_guardrails(self, decision, query, docs):
        text = (query or "").lower()
        status_was_changed = False

        impossible_patterns = [
            "increase my score", "change my result",
            "review my answers", "force refund",
        ]
        if any(p in text for p in impossible_patterns):
            decision.request_type = "invalid"
            decision.status = "replied"
            status_was_changed = True

        if "ban the seller" in text or "ban seller" in text:
            decision.status = "replied"
            status_was_changed = True

        if decision.status not in {"replied", "escalated"}:
            decision.status = "replied"
            status_was_changed = True

        if decision.request_type not in {"product_issue", "feature_request", "bug", "invalid"}:
            decision.request_type = "product_issue"

        # Regenerate justification if status was overridden
        if status_was_changed:
            if decision.status == "replied":
                decision.justification = (
                    f"Guardrail override: request contains patterns that cannot be "
                    f"fulfilled by any agent (human or automated). Replied with "
                    f"available corpus guidance instead of escalating."
                )

        return decision


