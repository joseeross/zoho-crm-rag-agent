"""Conversation loop: retrieval + Claude tool-use, with an offline demo
mode for running the repo with no API key.
"""
from __future__ import annotations

import json
import os
import re
import sys

from agent.claude_client import ClaudeAPIError, ClaudeClient
from agent.rag import Retriever
from agent.tools import TOOL_SCHEMAS, dispatch
from crm.client import MockCRMClient

SYSTEM_PROMPT = (
    "You are a CRM assistant. Use the search_contacts, get_deal_status, and "
    "create_lead tools when a question needs live CRM data. Use the "
    "retrieved policy context in the user's message (if any) to answer "
    "policy/process questions. Keep answers short and specific."
)

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


def _run_tool(block: dict) -> dict:
    """Runs one tool call. Bad input goes back to Claude as an error to correct."""
    result = {"type": "tool_result", "tool_use_id": block["id"]}
    try:
        result["content"] = json.dumps(dispatch(block["name"], block["input"]))
    except ValueError as exc:
        result["content"] = str(exc)
        result["is_error"] = True
    return result


def run_live_turn(
    client: ClaudeClient,
    retriever: Retriever,
    user_text: str,
    history: list[dict] | None = None,
) -> str:
    """Full agentic loop: retrieve -> call Claude -> dispatch tool calls -> respond.

    `history` carries the conversation between turns and is only updated when
    the turn succeeds. Retrieved context goes in the user message, not the
    system prompt: the API rejects thinking blocks whose earlier turns or
    system prompt have changed.
    """
    chunks = retriever.query(user_text)
    context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
    prompt = f"Retrieved context:\n{context}\n\nQuestion: {user_text}" if context else user_text

    messages = [*(history or []), {"role": "user", "content": prompt}]

    for _ in range(4):  # bounded loop: never spin forever on tool calls
        result = client.messages_create(messages=messages, system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS)
        stop_reason = result.get("stop_reason")
        content = result["content"]

        if stop_reason == "refusal":
            return "(Claude declined to answer that)"

        if stop_reason != "tool_use":
            text = "".join(b["text"] for b in content if b["type"] == "text")
            if not text:
                return f"(no answer returned; stop reason: {stop_reason})"
            if history is not None:
                history[:] = [*messages, {"role": "assistant", "content": content}]
            return text

        messages.append({"role": "assistant", "content": content})
        messages.append(
            {"role": "user", "content": [_run_tool(b) for b in content if b["type"] == "tool_use"]}
        )

    return "(gave up after too many tool-call rounds)"


# --- offline demo mode: deterministic routing so `python -m agent.cli`
# works with no API key, for reviewing the repo without credentials. It
# matches a known company name in the text rather than trying to parse
# free-form English — the live mode lets Claude handle that part.

_KNOWN_COMPANIES = [d.company for d in MockCRMClient()._deals]


def _mentioned_company(text: str) -> str | None:
    for company in _KNOWN_COMPANIES:
        # "Acme" is enough to match "Acme Corp"
        if re.search(rf"\b{re.escape(company.split()[0])}\b", text, re.IGNORECASE):
            return company
    return None


def run_offline_turn(retriever: Retriever, user_text: str) -> str:
    company = _mentioned_company(user_text)
    if company and re.search(r"\b(contacts?|who|email|phone)\b", user_text, re.IGNORECASE):
        contacts = dispatch("search_contacts", {"query": company})["contacts"]
        return "\n".join(
            f'{c["name"]} ({c["company"]}) — {c["email"]}, {c["phone"]}' for c in contacts
        )
    if company:
        d = dispatch("get_deal_status", {"company": company})["deal"]
        return (
            f'{d["company"]} — "{d["name"]}" deal is in stage "{d["stage"]}", '
            f'${d["amount"]:,.0f}, expected close {d["expected_close"]}.'
        )

    chunks = retriever.query(user_text, top_k=1)
    if chunks:
        best = chunks[0]
        answer = best.text.partition("\n\n")[2] or best.text
        return f"[retrieved: {best.source}, score={best.score:.2f}]\n{answer}"

    return "I don't have a tool or policy match for that in offline demo mode."


def main() -> None:
    retriever = Retriever(KNOWLEDGE_DIR)
    client = ClaudeClient()

    history: list[dict] = []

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
            try:
                print(run_live_turn(client, retriever, user_text, history))
            except ClaudeAPIError as exc:
                print(f"({exc})")
        else:
            print(run_offline_turn(retriever, user_text))
        print()


if __name__ == "__main__":
    sys.exit(main())
