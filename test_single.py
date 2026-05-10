"""Quick test of a single ticket to see LLM logs."""
from dotenv import load_dotenv
load_dotenv()

import logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')

import csv
from pathlib import Path
from agent import SupportTriageAgent

print("="*70)
print("SINGLE TICKET DEBUG TEST")
print("="*70)

agent = SupportTriageAgent(use_llm=True)

# Read first 1 ticket only
input_csv = Path("../support_tickets/support_tickets.csv")
with input_csv.open("r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))[:1]

for i, row in enumerate(rows, 1):
    print(f"\n{'='*70}")
    print(f"Ticket {i}: {row.get('Issue', '')[:100]}")
    print(f"Subject: {row.get('Subject', '')}")
    print(f"Company: {row.get('Company', '')}")
    print(f"{'='*70}")
    decision = agent.process_ticket(row.get("Issue", ""), row.get("Subject", ""), row.get("Company", ""))
    print(f"Status: {decision.status}")
    print(f"Response length: {len(decision.response)} chars")
    print(f"Response (first 200 chars): {decision.response[:200]}")
    print(f"Justification: {decision.justification}")

