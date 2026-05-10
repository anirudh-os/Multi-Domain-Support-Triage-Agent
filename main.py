"""Terminal entry point for the support triage agent."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime dependency
    def load_dotenv() -> None:
        return None

import config
from agent import SupportTriageAgent
from utils import setup_logging


# Load environment variables from .env file at startup
load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the support triage agent on the provided tickets CSV.")
    parser.add_argument("--input", type=Path, default=config.SUPPORT_ISSUES_DIR / "support_tickets.csv", help="Path to the input CSV")
    parser.add_argument("--output", type=Path, default=config.OUTPUT_CSV, help="Path to the output CSV")
    parser.add_argument("--no-llm", action="store_true", help="Disable Claude API usage and use the deterministic fallback only")
    parser.add_argument("--pause-seconds", type=float, default=0.0, help="Pause between rows in seconds; use 60 for quota-sensitive per-row runs")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing output file and skip already processed rows")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit this run to the first N unprocessed rows")
    return parser.parse_args()


def main() -> None:
    setup_logging(config.LOG_LEVEL)
    args = parse_args()

    agent = SupportTriageAgent(use_llm=not args.no_llm)
    count = agent.run_csv(
        args.input,
        args.output,
        pause_seconds=args.pause_seconds,
        resume=args.resume,
        max_rows=args.max_rows,
    )
    print(f"Wrote {count} predictions to {args.output}")


if __name__ == "__main__":
    main()