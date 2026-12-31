"""Conversation loop: retrieval + Claude tool-use, with an offline demo
mode for running the repo with no API key.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

from agent.claude_client import ClaudeAPIError, ClaudeClient
from agent.rag import Retriever
from agent.tools import TOOL_SCHEMAS, dispatch, use_crm
from crm.client import CRMError, CRMWriteUnknown, MockCRMClient, create_crm_client

SYSTEM_PROMPT = (
    "You are a CRM assistant. Use the search_contacts, get_deal_status, and "
    "create_lead tools when a question needs live CRM data. Use the "
    "retrieved policy context in the user's message (if any) to answer "
    "policy/process questions; if none was retrieved, say you have no "
    "policy on file rather than guessing. Keep answers short and specific."
)

SAMPLE_KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


def _confirm_write(tool_input: dict) -> bool:
    print(f"About to create this lead in Zoho: {json.dumps(tool_input, ensure_ascii=False)}")
    print("Zoho automations and cadences are switched off for it.")
    return input("Create it? [y/N] ").strip().lower() in ("y", "yes")


@dataclass
class WriteLog:
    """What one turn did, or may have done, to the CRM."""

    entries: list[str] = field(default_factory=list)
    uncertain: bool = False

    def add_uncertain(self, name: str, reason: str) -> None:
        self.entries.append(f"Lead for {name} not confirmed. {reason}")
        self.uncertain = True


def _run_tool(block: dict, confirm: Callable[[dict], bool] | None, writes: WriteLog) -> dict:
    """Runs one tool call. Failures go back to Claude as errors to act on.

    Leads created, or possibly created, are added to `writes`.
    """
    result = {"type": "tool_result", "tool_use_id": block["id"]}
    is_write = block["name"] == "create_lead"
    if is_write and writes.uncertain:
        result["content"] = (
            "Not attempted: an earlier lead in this turn was not confirmed. "
            "Ask the user to check the CRM first."
        )
        result["is_error"] = True
        return result
    if is_write and confirm and not confirm(block["input"]):
        result["content"] = "The user declined. No lead was created."
        return result

    name = block["input"].get("name")
    try:
        output = dispatch(block["name"], block["input"])
        if output.get("created"):
            writes.entries.append(f"Created lead {output['lead_id']} for {name}.")
        result["content"] = json.dumps(output)
    except CRMWriteUnknown as exc:
        writes.add_uncertain(name, str(exc))
        result["content"] = str(exc)
        result["is_error"] = True
    except (ValueError, CRMError) as exc:
        result["content"] = str(exc)
        result["is_error"] = True
    except BaseException:  # including Ctrl-C while waiting for the CRM
        if is_write:
            writes.add_uncertain(name, "It was interrupted: check the CRM before retrying.")
        raise
    return result


def run_live_turn(
    client: ClaudeClient,
    retriever: Retriever | None,
    user_text: str,
    history: list[dict] | None = None,
    confirm: Callable[[dict], bool] | None = None,
) -> str:
    """Runs one user turn and returns the reply.

    Any CRM writes are listed after the reply, whatever Claude says about
    them. `history` carries the conversation between turns. If a turn fails,
    its messages are dropped but its writes are still recorded there.
    `confirm`, if given, is asked before a lead is created.
    """
    history = [] if history is None else history
    writes = WriteLog()
    messages = None
    try:
        reply, messages = _run_loop(client, retriever, user_text, history, confirm, writes)
    except (KeyboardInterrupt, EOFError):
        reply = "(interrupted)"
    except Exception as exc:
        if not writes.entries:
            raise
        reply = f"({exc})" if isinstance(exc, ClaudeAPIError) else f"(unexpected error: {exc!r})"

    note = "CRM activity: " + " ".join(writes.entries)
    if messages is not None:
        history[:] = messages
    elif writes.entries:
        history += [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": f"This turn did not finish. {note}"},
        ]
    return f"{reply}\n[{note}]" if writes.entries else reply


def _run_loop(
    client: ClaudeClient,
    retriever: Retriever | None,
    user_text: str,
    history: list[dict],
    confirm: Callable[[dict], bool] | None,
    writes: WriteLog,
) -> tuple[str, list[dict] | None]:
    """retrieve -> call Claude -> dispatch tool calls -> respond.

    Returns the reply and the new history, or None if the turn did not finish.
    Retrieved context goes in the user message, not the system prompt: the API
    rejects thinking blocks whose earlier turns or system prompt have changed.
    """
    chunks = retriever.query(user_text) if retriever else []
    context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
    prompt = f"Retrieved context:\n{context}\n\nQuestion: {user_text}" if context else user_text

    messages = [*history, {"role": "user", "content": prompt}]

    for _ in range(4):  # bounded loop: never spin forever on tool calls
        result = client.messages_create(messages=messages, system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS)
        stop_reason = result.get("stop_reason")
        content = result["content"]

        if stop_reason == "refusal":
            return "(Claude declined to answer that)", None

        if stop_reason != "tool_use":
            text = "".join(b["text"] for b in content if b["type"] == "text")
            if not text:
                return f"(no answer returned; stop reason: {stop_reason})", None
            return text, [*messages, {"role": "assistant", "content": content}]

        messages.append({"role": "assistant", "content": content})
        tool_results = [_run_tool(b, confirm, writes) for b in content if b["type"] == "tool_use"]
        messages.append({"role": "user", "content": tool_results})

    return "(gave up after too many tool-call rounds)", None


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
        contacts = dispatch("search_contacts", {"query": company, "fields": ["email", "phone"]})["contacts"]
        return "\n".join(
            f'{c["name"]} ({c["company"]}) — {c["email"]}, {c["phone"]}' for c in contacts
        )
    if company:
        d = dispatch("get_deal_status", {"company": company})["deals"][0]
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


def main() -> str | None:
    """Returns an error message if the settings are unusable."""
    client = ClaudeClient()
    try:
        crm = create_crm_client()
    except CRMError as exc:
        return str(exc)
    sample_data = isinstance(crm, MockCRMClient)
    if not sample_data and not client.available:
        return "Zoho credentials are set, but ANTHROPIC_API_KEY is not. Offline mode only works with sample data."
    use_crm(crm)

    # The bundled policies are fictional, so never answer real CRM users from them.
    knowledge_dir = os.environ.get("KNOWLEDGE_DIR") or (SAMPLE_KNOWLEDGE_DIR if sample_data else None)
    try:
        retriever = Retriever(knowledge_dir) if knowledge_dir else None
    except ValueError as exc:
        return str(exc)

    history: list[dict] = []

    mode = "live" if client.available else "offline demo"
    data = "sample data" if sample_data else "Zoho CRM"
    print(f"Zoho CRM RAG Agent ({mode} mode, {data}). Ctrl-D to exit.")
    if client.available:
        print("Your questions and the CRM records they need are sent to Anthropic's API.")
    if retriever is None:
        print("No policies loaded. Set KNOWLEDGE_DIR to a folder of your own .md files.")
    print()

    while True:
        try:
            user_text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue

        if client.available:
            try:
                confirm = None if sample_data else _confirm_write
                print(run_live_turn(client, retriever, user_text, history, confirm))
            except ClaudeAPIError as exc:
                print(f"({exc})")
        else:
            print(run_offline_turn(retriever, user_text))
        print()


if __name__ == "__main__":
    sys.exit(main())
