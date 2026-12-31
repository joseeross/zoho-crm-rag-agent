"""Tool schemas (for Claude's native tool-use) and their dispatch."""
from __future__ import annotations

import re
from dataclasses import asdict

from crm.client import CRMClient, MockCRMClient

# Swap MockCRMClient() -> ZohoCRMClient() here once that stub is implemented. Nothing else in the agent needs to change — that's the point of
# coding to the CRMClient interface.
_crm: CRMClient = MockCRMClient()

TOOL_SCHEMAS = [
    {
        "name": "search_contacts",
        "description": "Search CRM contacts by name or company.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_deal_status",
        "description": "Look up the current stage, amount, and expected close date of a deal by company name.",
        "input_schema": {
            "type": "object",
            "properties": {"company": {"type": "string"}},
            "required": ["company"],
        },
    },
    {
        "name": "create_lead",
        "description": "Create a new CRM lead. If a matching contact already exists, returns that contact instead of creating a duplicate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "company": {"type": "string"},
                "email": {"type": "string"},
            },
            "required": ["name", "company", "email"],
        },
    },
]


def _required(tool_input: dict, field: str) -> str:
    value = tool_input.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' is required and must be non-empty text")
    return value.strip()


def dispatch(tool_name: str, tool_input: dict) -> dict:
    """Runs a tool call and returns a JSON-serializable result for Claude.

    Raises ValueError for an unknown tool or invalid input.
    """
    if tool_name == "search_contacts":
        contacts = _crm.search_contacts(_required(tool_input, "query"))
        return {"contacts": [asdict(c) for c in contacts]}

    if tool_name == "get_deal_status":
        deal = _crm.get_deal_status(_required(tool_input, "company"))
        if deal is None:
            return {"found": False}
        return {"found": True, "deal": asdict(deal)}

    if tool_name == "create_lead":
        name = _required(tool_input, "name")
        company = _required(tool_input, "company")
        email = _required(tool_input, "email")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ValueError(f"'{email}' is not a valid email address")

        existing = _crm.find_duplicate(name, email)
        if existing is not None:
            return {"created": False, "existing_contact": asdict(existing)}
        return {"created": True, "lead_id": _crm.create_lead(name, company, email)}

    raise ValueError(f"Unknown tool: {tool_name}")
