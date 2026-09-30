"""Conversation loop: retrieval + Claude tool-use, with an offline demo
mode for running the repo with no API key.
"""
from __future__ import annotations

import os
import sys

from agent.claude_client import ClaudeClient
from agent.rag import Retriever
from agent.tools import TOOL_SCHEMAS, dispatch
from crm.client import MockCRMClient

SYSTEM_PROMPT = (
    "You are a CRM assistant. Use the search_contacts, get_deal_status, and "
    "create_lead tools when a question needs live CRM data. Use the "
    "retrieved policy context below (if any) to answer policy/process "
    "questions. Keep answers short and specific."
)

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


def run_live_turn(client: ClaudeClient, retriever: Retriever, user_text: str) -> str:
    """Full agentic loop: retrieve -> call Claude -> dispatch tool calls -> respond."""
    chunks = retriever.query(user_text)
    context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
    system = SYSTEM_PROMPT + (f"\n\nRetrieved context:\n{context}" if context else "")

    messages = [{"role": "user", "content": user_text}]

    for _ in range(4):  # bounded loop: never spin forever on tool calls
        result = client.messages_create(messages=messages, system=system, tools=TOOL_SCHEMAS)
        stop_reason = result.get("stop_reason")
        content = result["content"]

        if stop_reason != "tool_use":
            return "".join(b["text"] for b in content if b["type"] == "text")

        messages.append({"role": "assistant", "content": content})
        tool_results = []
        for block in content:
            if block["type"] == "tool_use":
                output = dispatch(block["name"], block["input"])
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": str(output),
                    }
                )
        messages.append({"role": "user", "content": tool_results})

    return "(gave up after too many tool-call rounds)"


# --- offline demo mode: deterministic routing so `python -m agent.cli`
# works with no API key, for reviewing the repo without credentials. It
# matches a known company name in the text rather than trying to parse
# free-form English — the live mode lets Claude handle that part.

_KNOWN_COMPANIES = [d.company for d in MockCRMClient()._deals]


def _mentioned_company(text: str) -> str | None:
    for company in _KNOWN_COMPANIES:
        if company.lower() in text.lower():
            return company
    return None


def run_offline_turn(retriever: Retriever, user_text: str) -> str:
    if "deal" in user_text.lower():
        company = _mentioned_company(user_text)
        if company is None:
            return "Which company's deal? (offline demo only recognizes seeded companies)"
        result = dispatch("get_deal_status", {"company": company})
        d = result["deal"]
        return (
            f'{d["company"]} — "{d["name"]}" deal is in stage "{d["stage"]}", '
            f'${d["amount"]:,.0f}, expected close {d["expected_close"]}.'
        )

    chunks = retriever.query(user_text)
    if chunks:
        best = chunks[0]
        return f"[retrieved: {best.source}, score={best.score:.2f}]\n{best.text.strip().splitlines()[2]}"

    return "I don't have a tool or policy match for that in offline demo mode."


def main() -> None:
    retriever = Retriever(KNOWLEDGE_DIR)
    client = ClaudeClient()

    mode = "live" if client.available else "offline demo"
    print(f"Zoho CRM RAG Agent ({mode} mode). Ctrl-D to exit.\n")

    while True:
        try:
            user_text = input("> ").strip()
        except EOFError:
            print()
            break
        if not user_text:
            continue

        if client.available:
            print(run_live_turn(client, retriever, user_text))
        else:
            print(run_offline_turn(retriever, user_text))
        print()


if __name__ == "__main__":
    sys.exit(main())
